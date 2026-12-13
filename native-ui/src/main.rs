mod app;
mod client;
mod convert;
mod engine;
mod sampling;
mod widget;
mod workflow;
use client::{Command, Event};
use eframe::egui;
use std::{path::PathBuf, time::Duration};
use workflow::{Document, Result};

async fn probe(
    port: u16,
    doc: &mut Document,
    submit: bool,
    cancel: bool,
    export: Option<PathBuf>,
    repeat: usize,
    mut edits: Vec<(String, String, serde_json::Value)>,
) -> Result<()> {
    let mut channel = client::start(port, None)?;
    let mut completed = false;
    let mut queued = false;
    let mut retries = 0;
    let mut acknowledged = false;
    let mut submitted = 0;
    let mut started = std::time::Instant::now();
    let queue = |channel: &client::Channel, doc: &Document| -> Result<()> {
        let id = uuid::Uuid::new_v4().to_string();
        channel
            .commands
            .try_send(Command::Queue(doc.payload(&channel.id, &id)?))?;
        Ok(())
    };
    loop {
        let e = tokio::select! {
            event=channel.events.recv()=>match event{Some(e)=>e,None=>break},
            Ok(())=channel.preview.changed()=>{
                if let Some((_,img))=&*channel.preview.borrow_and_update(){
                    println!("preview={}x{}",img.width(),img.height());
                }
                continue;
            }
        };
        match e {
            Event::Catalog(v) => {
                if doc.workflow.is_some() {
                    doc.compile(&v)?;
                    println!(
                        "compiled={}",
                        doc.prompt
                            .as_ref()
                            .and_then(serde_json::Value::as_object)
                            .map_or(0, |n| n.len())
                    );
                }
                if !edits.is_empty() {
                    let graph = doc.graph()?;
                    for (id, name, new) in edits.drain(..) {
                        let i = graph
                            .nodes
                            .iter()
                            .position(|n| n.id == id)
                            .ok_or("Unknown node")?;
                        widget::Field::bind(doc, &v, &id, &name, i)
                            .ok_or("Unsupported widget")?
                            .change(new)?
                            .apply(doc, true);
                    }
                }
                if let Some(steps) = sampling::Steps::detect(doc) {
                    let [k, f, e] = steps.before;
                    println!("step_presets={k}/{f}/{e}");
                }
                if let Some(path) = export.as_deref() {
                    doc.export(path, true)?;
                    return Ok(());
                }
                let nodes = v.as_object().ok_or("Invalid node metadata")?;
                println!(
                    "catalog={} custom={:?}",
                    nodes.len(),
                    [
                        "FaceDetailer",
                        "AnimaTeaCache",
                        "BlackwellGuardedCache",
                        "AnimaBoosterLoader",
                        "SaveImageAdvanced",
                        "UltralyticsDetectorProvider"
                    ]
                    .iter()
                    .filter(|k| nodes.contains_key(**k))
                    .collect::<Vec<_>>()
                );
            }
            Event::Online(true) if submit && !queued => {
                started = std::time::Instant::now();
                queue(&channel, doc)?;
                submitted += 1;
                queued = true;
            }
            Event::Submitted(id) => {
                println!("submitted={id}");
                if cancel {
                    channel.commands.try_send(Command::Cancel)?;
                }
            }
            Event::History(rows) => {
                println!("history={}", rows.len());
                if !submit || (completed && submitted == repeat) {
                    return Ok(());
                }
                if completed {
                    completed = false;
                    started = std::time::Instant::now();
                    queue(&channel, doc)?;
                    submitted += 1;
                }
            }
            Event::Pending(n) => println!("queue={n}"),
            Event::Done(id, ok) => {
                println!("completed={id} success={ok}");
                if cancel {
                    return if acknowledged && !ok {
                        Ok(())
                    } else {
                        Err("Expected targeted cancellation".into())
                    };
                }
                if !ok {
                    return Err("Backend rejected job".into());
                }
                completed = true;
            }
            Event::Image(img) => println!(
                "result={}x{} ready_us={}",
                img.width(),
                img.height(),
                started.elapsed().as_micros()
            ),
            Event::Notice(s) if cancel && s == "Cancellation requested" => {
                acknowledged = true;
                println!("cancel=acknowledged");
            }
            Event::Error(s) if acknowledged && s.starts_with("execution_interrupted") => {}
            Event::Notice(s) if queued && s.starts_with("Offline") && retries < 2 => {
                retries += 1;
                println!("retry={retries}");
            }
            Event::Error(s) | Event::Notice(s) => return Err(s.into()),
            _ => {}
        }
    }
    Err("Client closed".into())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let (mut port, mut submit, mut check, mut smoke) = (8188u16, false, false, false);
    let mut file = None;
    let mut sd_port = None;
    let mut sd_output = None;
    let mut bench = None;
    let mut cancel = false;
    let mut export = None;
    let mut repeat = 1usize;
    let mut edits = Vec::new();
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--port") => {
                port = args
                    .next()
                    .ok_or("missing port")?
                    .to_str()
                    .ok_or("port")?
                    .parse()?
            }
            Some("--sd-port") => {
                sd_port = Some(
                    args.next()
                        .ok_or("missing sd-server port")?
                        .to_str()
                        .ok_or("invalid port")?
                        .parse::<u16>()?,
                )
            }
            Some("--sd-output") => {
                sd_output = Some(PathBuf::from(args.next().ok_or("missing destination")?))
            }
            Some("--workflow") => file = Some(PathBuf::from(args.next().ok_or("missing file")?)),
            Some("--probe") => check = true,
            Some("--export-api") => {
                export = Some(PathBuf::from(args.next().ok_or("missing output")?))
            }
            Some("--enqueue") => submit = true,
            Some("--smoke") => smoke = true,
            Some("--cancel") => cancel = true,
            Some("--set-input") => {
                let mut arg = || {
                    args.next()
                        .and_then(|s| s.into_string().ok())
                        .ok_or("Expected ID NAME JSON")
                };
                edits.push((arg()?, arg()?, serde_json::from_str(&arg()?)?));
            }
            Some("--repeat") => {
                repeat = args
                    .next()
                    .ok_or("missing count")?
                    .to_str()
                    .ok_or("count")?
                    .parse()?
            }
            Some("--bench") => {
                bench = Some(
                    args.next()
                        .ok_or("missing count")?
                        .to_str()
                        .ok_or("count")?
                        .parse::<usize>()?,
                )
            }
            _ => {
                return Err(
                    "Options: --port N --workflow PATH --probe [--enqueue [--cancel]] --smoke --bench COUNT"
                        .into(),
                );
            }
        }
    }
    if !edits.is_empty() && (!check || file.is_none() || bench.is_some()) {
        return Err("--set-input requires --probe --workflow".into());
    }
    if export.is_some() && (!check || file.is_none() || submit || bench.is_some()) {
        return Err("--export-api requires --probe --workflow without --enqueue or --bench".into());
    }
    if repeat != 1 && (!submit || cancel || !(2..=128).contains(&repeat) || bench.is_some()) {
        return Err(
            "--repeat requires --probe --enqueue, 2 to 128 jobs and no cancellation".into(),
        );
    }
    if cancel && !submit {
        return Err("--cancel only targets a new --enqueue job".into());
    }
    if submit && (!check || file.is_none()) {
        return Err("--enqueue requires --probe --workflow PATH".into());
    }
    if (sd_port.is_some()
        && (sd_port == Some(0)
            || sd_port == Some(port)
            || bench.is_some()
            || smoke
            || cancel
            || !edits.is_empty()
            || export.is_some()
            || repeat != 1))
        || (sd_output.is_some() && (!check || !submit || sd_port.is_none()))
        || (check && sd_port.is_some() && sd_output.is_none())
    {
        return Err("Use --sd-port N for the optional base render. Headless use requires --probe --workflow API.json --enqueue --sd-output NEW.png".into());
    }
    let engine = sd_port.map_or(engine::Engine::Comfy, engine::Engine::NativeBase);
    let mut doc = if let Some(count) = bench {
        app::synthetic(count)?
    } else if let Some(f) = file {
        Document::load(&f)?
    } else {
        app::example()?
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    if let Some(path) = sd_output {
        let job = engine.base_job(&doc, path)?;
        rt.block_on(job.execute())?;
        println!("Base image saved at 832x1216. Detailers and upscale require ComfyUI.");
        return Ok(());
    }
    if check {
        return rt.block_on(async {
            tokio::time::timeout(
                Duration::from_secs(480),
                probe(port, &mut doc, submit, cancel, export, repeat, edits),
            )
            .await?
        });
    }
    let _guard = rt.enter();
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1370., 840.])
            .with_min_inner_size([920., 540.]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "Blackwell · Native UI",
        opts,
        Box::new(move |cc| {
            Ok(Box::new(app::App::new(
                cc,
                doc,
                port,
                smoke,
                bench.is_some(),
                engine,
            )?))
        }),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
