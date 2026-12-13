use crate::workflow::Result;
use eframe::egui;
use futures_util::StreamExt;
use reqwest::{Client, Response};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{sync::Arc, time::Duration};
use tokio::sync::{mpsc, watch};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Bytes, Message},
};

pub enum Command {
    Queue(Value),
    Cancel,
    Refresh,
    View(Value),
}
pub enum Event {
    Online(bool),
    Catalog(Value),
    History(Vec<(String, String, Option<Value>)>),
    Pending(usize),
    Submitted(String),
    Done(String, bool),
    Image(egui::ColorImage),
    Notice(String),
    Error(String),
}
impl Channel {
    pub fn set_previews(&self, enabled: bool) {
        self.live.store(enabled, Ordering::Relaxed)
    }
}
pub struct Channel {
    live: Arc<AtomicBool>,
    pub id: String,
    pub commands: mpsc::Sender<Command>,
    pub events: mpsc::Receiver<Event>,
    pub progress: watch::Receiver<(String, u64, u64)>,
    pub preview: watch::Receiver<Option<(String, Arc<egui::ColorImage>)>>,
}
struct Backend {
    live: Arc<AtomicBool>,
    client: Client,
    base: String,
    id: String,
    events: mpsc::Sender<Event>,
    commands: mpsc::Receiver<Command>,
    progress: watch::Sender<(String, u64, u64)>,
    raw: watch::Sender<Option<(String, Bytes)>>,
    ctx: Option<egui::Context>,
    active: Option<String>,
}
fn wake(ctx: &Option<egui::Context>) {
    if let Some(c) = ctx {
        c.request_repaint()
    }
}
pub fn start(port: u16, ctx: Option<egui::Context>) -> Result<Channel> {
    let client = Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()?;
    let (tx, events) = mpsc::channel(64);
    let (commands, rx) = mpsc::channel(4);
    let (p, progress) = watch::channel((String::new(), 0, 0));
    let (raw, mut source) = watch::channel::<Option<(String, Bytes)>>(None);
    let (frame, preview) = watch::channel(None);
    let id = uuid::Uuid::new_v4().to_string();
    let live = Arc::new(AtomicBool::new(true));
    let mut backend = Backend {
        live: live.clone(),
        client,
        base: format!("http://127.0.0.1:{port}"),
        id: id.clone(),
        events: tx,
        commands: rx,
        progress: p,
        raw,
        ctx: ctx.clone(),
        active: None,
    };
    let show = live.clone();
    tokio::spawn(async move {
        let mut next = tokio::time::Instant::now();
        while source.changed().await.is_ok() {
            if source.borrow().is_some() {
                tokio::time::sleep_until(next).await;
            }
            let Some((key, data)) = source.borrow_and_update().clone() else {
                frame.send_replace(None);
                continue;
            };
            if !show.load(Ordering::Relaxed) {
                frame.send_replace(None);
                continue;
            }
            next = tokio::time::Instant::now() + Duration::from_millis(125);
            if let Ok(Ok(img)) = tokio::task::spawn_blocking(move || decode(data, 640)).await
                && show.load(Ordering::Relaxed)
                && source.borrow().as_ref().is_some_and(|(id, _)| id == &key)
            {
                frame.send_replace(Some((key, Arc::new(img))));
                wake(&ctx);
            }
        }
    });
    tokio::spawn(async move {
        while !backend.events.is_closed() {
            if let Err(e) = backend.session(port).await {
                backend.emit(Event::Online(false)).await;
                backend.emit(Event::Notice(format!("Offline · {e}"))).await;
                tokio::time::sleep(Duration::from_secs(3)).await;
            }
        }
    });
    Ok(Channel {
        live,
        id,
        commands,
        events,
        progress,
        preview,
    })
}
pub(crate) async fn bytes(response: Response, cap: usize) -> Result<Vec<u8>> {
    let mut parts = response.error_for_status()?.bytes_stream();
    let mut out = Vec::new();
    while let Some(chunk) = parts.next().await {
        let b = chunk?;
        if out.len() + b.len() > cap {
            return Err("Local response exceeds memory budget".into());
        }
        out.extend_from_slice(&b);
    }
    Ok(out)
}
pub(crate) fn decode(data: impl AsRef<[u8]>, max: u32) -> Result<egui::ColorImage> {
    let mut r = image::ImageReader::new(std::io::Cursor::new(data)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(160 << 20);
    r.limits(limits);
    let img = r.decode()?;
    let thumb = if img.width().max(img.height()) <= max {
        img
    } else {
        img.thumbnail(max, max)
    };
    let size = [thumb.width() as usize, thumb.height() as usize];
    if let Some(rgb) = thumb.as_rgb8() {
        return Ok(egui::ColorImage::from_rgb(size, rgb.as_raw()));
    }
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        size,
        thumb.into_rgba8().as_raw(),
    ))
}
fn preview_bytes<'a>(data: &'a [u8], id: &str) -> Option<&'a [u8]> {
    if !(9..=8 * 1024 * 1024).contains(&data.len()) {
        return None;
    }
    let word = |offset| u32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
    match word(0) {
        1 if matches!(word(4), 1 | 2) => Some(&data[8..]),
        4 => {
            let end = 8 + word(4) as usize;
            let meta: Value = serde_json::from_slice(data.get(8..end)?).ok()?;
            if let Some(key) = meta["prompt_id"].as_str()
                && key != id
            {
                return None;
            }
            data.get(end..)
        }
        _ => None,
    }
}
fn output(entry: &Value) -> Option<Value> {
    entry["outputs"]
        .as_object()?
        .values()
        .filter_map(|n| n["images"].as_array())
        .flatten()
        .find(|f| f["type"] == "output" && f["filename"].is_string())
        .cloned()
}
impl Backend {
    async fn emit(&self, e: Event) {
        if self.events.send(e).await.is_ok() {
            wake(&self.ctx)
        }
    }
    async fn get(&self, path: &str) -> Result<Value> {
        let b = bytes(
            self.client
                .get(format!("{}{path}", self.base))
                .send()
                .await?,
            32 << 20,
        )
        .await?;
        Ok(serde_json::from_slice(&b)?)
    }
    async fn history(&self) -> Result<()> {
        let v = self.get("/history?max_items=16").await?;
        let items = v
            .as_object()
            .ok_or("Unexpected history")?
            .iter()
            .rev()
            .map(|(id, e)| {
                (
                    id.clone(),
                    e["status"]["status_str"]
                        .as_str()
                        .unwrap_or("unknown")
                        .into(),
                    output(e),
                )
            })
            .collect();
        self.emit(Event::History(items)).await;
        Ok(())
    }
    async fn image(&self, file: &Value) -> Result<()> {
        let q = ["filename", "subfolder", "type"].map(|k| (k, file[k].as_str().unwrap_or("")));
        let r = self
            .client
            .get(format!("{}/view", self.base))
            .query(&q)
            .send()
            .await?;
        let raw = bytes(r, 64 << 20).await?;
        let img = tokio::task::spawn_blocking(move || decode(raw, 1280)).await??;
        self.emit(Event::Image(img)).await;
        Ok(())
    }
    async fn reconcile(&mut self) -> Result<()> {
        let Some(id) = self.active.clone() else {
            return Ok(());
        };
        let history = self.get(&format!("/history/{id}")).await?;
        let Some(entry) = history.get(&id) else {
            return Ok(());
        };
        let ok = entry["status"]["completed"] == true && entry["status"]["status_str"] == "success";
        self.active = None;
        self.raw.send_replace(None);
        self.emit(Event::Done(id, ok)).await;
        if ok && let Some(f) = output(entry) {
            self.image(&f).await?
        }
        self.history().await
    }
    async fn command(&mut self, c: Command) -> Result<()> {
        match c {
            Command::Queue(req) => {
                if self.active.is_some() {
                    return Err("A request is already active".into());
                }
                let id = uuid::Uuid::parse_str(req["prompt_id"].as_str().ok_or("Missing job ID")?)?
                    .to_string();
                let r = self
                    .client
                    .post(format!("{}/prompt", self.base))
                    .json(&req)
                    .send()
                    .await?
                    .error_for_status()?;
                let reply: Value = r.json().await?;
                if reply["prompt_id"] != id {
                    return Err("Unexpected job ID".into());
                }
                self.progress.send_replace((String::new(), 0, 0));
                self.active = Some(id.clone());
                self.emit(Event::Submitted(id)).await;
            }
            Command::Cancel => {
                if let Some(id) = self.active.clone() {
                    let reply: Value = self
                        .client
                        .post(format!("{}/api/jobs/{id}/cancel", self.base))
                        .send()
                        .await?
                        .error_for_status()?
                        .json()
                        .await?;
                    if reply["cancelled"] == true {
                        self.emit(Event::Notice("Cancellation requested".into()))
                            .await;
                        let queue = self.get("/queue").await?;
                        let running = queue["queue_running"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .any(|j| j[1] == id);
                        self.reconcile().await?;
                        if !running && self.active.is_some() {
                            self.active = None;
                            self.raw.send_replace(None);
                            self.emit(Event::Done(id, false)).await;
                        }
                    }
                }
            }
            Command::Refresh => self.history().await?,
            Command::View(file) => self.image(&file).await?,
        }
        Ok(())
    }
    async fn session(&mut self, port: u16) -> Result<()> {
        let (mut ws, _) =
            connect_async(format!("ws://127.0.0.1:{port}/ws?clientId={}", self.id)).await?;
        let catalog = self.get("/object_info").await?;
        self.emit(Event::Catalog(catalog)).await;
        self.emit(Event::Online(true)).await;
        self.reconcile().await?;
        self.history().await?;
        let mut timer = tokio::time::interval(Duration::from_secs(5));
        loop {
            tokio::select! {
                cmd=self.commands.recv()=>match cmd {
                    Some(c)=>{
                        let submit=matches!(&c,Command::Queue(_));
                        if let Err(e)=self.command(c).await{
                            if submit && self.active.is_none(){self.emit(Event::Done(String::new(),false)).await}
                            self.emit(Event::Error(e.to_string())).await;
                        }
                    },
                    None=>return Ok(())
                },
                _=timer.tick(),if self.active.is_some()=>self.reconcile().await?,
                m=ws.next()=>match m.ok_or("WebSocket ended")?? {
                    Message::Close(_)=>return Err("WebSocket closed".into()),
                    Message::Binary(b)=>{
                        if self.live.load(Ordering::Relaxed) && let Some(id)=&self.active && let Some(data)=preview_bytes(&b,id){
                            self.raw.send_replace(Some((id.clone(),b.slice(b.len()-data.len()..))));
                        }
                    }
                    Message::Text(t)=>{
                        let event:Value=serde_json::from_str(&t)?;
                        let d=&event["data"];
                        let kind=event["type"].as_str().unwrap_or("");
                        if kind=="status" {
                            if let Some(n)=d["status"]["exec_info"]["queue_remaining"].as_u64(){self.emit(Event::Pending(n as usize)).await;}
                            continue
                        }
                        if self.active.is_none() || self.active.as_deref()!=d["prompt_id"].as_str(){continue}
                        match kind{
                            "executing" if d["node"].is_null()=>self.reconcile().await?,
                            "executing"|"progress"=>{
                                self.progress.send_replace((d["node"].as_str().unwrap_or("").into(),d["value"].as_u64().unwrap_or(0),d["max"].as_u64().unwrap_or(0)));
                                if let Some(ctx)=&self.ctx {ctx.request_repaint_after(Duration::from_millis(50));}
                            }
                            "execution_error"|"execution_interrupted"=>{
                                self.emit(Event::Error(format!("{kind} · {}",d["node_id"]))).await;
                                self.reconcile().await?;
                            }
                            _=>{}
                        }
                    }
                    _=>{}
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decode_preserves_rgb_alpha_and_thumbnails() -> Result<()> {
        use image::DynamicImage;
        for image in [
            DynamicImage::ImageRgb8(image::RgbImage::from_fn(43, 21, |x, y| {
                image::Rgb([x as u8, y as u8, 190])
            })),
            DynamicImage::ImageRgba8(image::RgbaImage::from_fn(43, 21, |x, y| {
                image::Rgba([110, 225, x as u8, y as u8])
            })),
            DynamicImage::ImageLuma8(image::GrayImage::from_fn(43, 21, |x, _| {
                image::Luma([x as u8])
            })),
        ] {
            let mut buf = std::io::Cursor::new(Vec::new());
            image.write_to(&mut buf, image::ImageFormat::Png)?;
            for max in [12, 64] {
                let expected = if max < 43 {
                    image.thumbnail(max, max)
                } else {
                    image.clone()
                }
                .into_rgba8();
                let rgb = decode(buf.get_ref(), max)?;
                let old = egui::ColorImage::from_rgba_unmultiplied(
                    [expected.width() as usize, expected.height() as usize],
                    expected.as_raw(),
                );
                assert_eq!(old.size, rgb.size);
                assert_eq!(old.pixels, rgb.pixels);
            }
        }
        Ok(())
    }

    #[test]
    fn bounded_binary_protocol() {
        let b = [0, 0, 0, 1, 0, 0, 0, 2, 8];
        assert_eq!(preview_bytes(&b, "x"), Some(&b[8..]));
        assert!(preview_bytes(&b[..7], "x").is_none());
        let meta = br#"{"prompt_id":"mine"}"#;
        let frame = [
            &4u32.to_be_bytes()[..],
            &(meta.len() as u32).to_be_bytes(),
            meta,
            &[9],
        ]
        .concat();
        assert!(preview_bytes(&frame, "other").is_none());
        assert_eq!(preview_bytes(&frame, "mine"), Some(&[9u8][..]));
        assert!(preview_bytes(&frame[..11], "mine").is_none());
    }
}
