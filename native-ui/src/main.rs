mod app;
mod client;
mod workflow;
use client::{Command, Event};
use eframe::egui;
use std::{path::PathBuf, time::Duration};
use workflow::{Document, Result};

async fn probe(port: u16, doc: &Document, submit: bool) -> Result<()> {
    let mut channel = client::start(port, None)?;
    let mut completed = false;
    let mut queued = false;
    while let Some(e) = channel.events.recv().await {
        match e {
            Event::Catalog(v) => {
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
                let id = uuid::Uuid::new_v4().to_string();
                channel
                    .commands
                    .try_send(Command::Queue(doc.payload(&channel.id, &id)?))?;
                queued = true;
            }
            Event::Submitted(id) => println!("submitted={id}"),
            Event::History(rows) => {
                println!("history={}", rows.len());
                if !submit || completed {
                    return Ok(());
                }
            }
            Event::Pending(n) => println!("queue={n}"),
            Event::Done(id, ok) => {
                println!("completed={id} success={ok}");
                if !ok {
                    return Err("Backend rejected job".into());
                }
                completed = true;
            }
            Event::Image(img) => println!("result={}x{}", img.width(), img.height()),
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
    let mut bench = None;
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
            Some("--workflow") => file = Some(PathBuf::from(args.next().ok_or("missing file")?)),
            Some("--probe") => check = true,
            Some("--enqueue") => submit = true,
            Some("--smoke") => smoke = true,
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
                    "Options: --port N --workflow PATH --probe [--enqueue] --smoke --bench COUNT"
                        .into(),
                );
            }
        }
    }
    if submit && (!check || file.is_none()) {
        return Err("--enqueue requires --probe --workflow PATH".into());
    }
    let doc = if let Some(count) = bench {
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
    if check {
        return rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(480), probe(port, &doc, submit)).await?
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
            )?))
        }),
    )
    .map_err(|e| e.to_string())?;
    Ok(())
}
