//! Compatibility mode only. No native bridge, script injection or remote navigation.
use std::time::{Duration, Instant};
use tao::{
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::WindowBuilder,
};
use wry::{NewWindowResponse, WebViewBuilder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut port = 8188u16;
    let mut smoke = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" => port = args.next().ok_or("missing port")?.parse()?,
            "--smoke" => smoke = true,
            _ => return Err("Expected --port N or --smoke".into()),
        }
    }
    let origin = format!("http://127.0.0.1:{port}/");
    let events = EventLoop::new();
    let window = WindowBuilder::new()
        .with_title("Blackwell · Original ComfyUI · WebView2")
        .with_inner_size(tao::dpi::LogicalSize::new(1370., 840.))
        .build(&events)?;
    if std::env::var_os("BLACKWELL_IDLE_SAMPLE").is_some() {
        window.set_minimized(true);
    }
    let site = origin.clone();
    let view = WebViewBuilder::new()
        .with_url(&origin)
        .with_devtools(false)
        .with_navigation_handler(move |url| url.starts_with(&site))
        .with_new_window_req_handler(|_, _| NewWindowResponse::Deny)
        .with_on_page_load_handler(move |event, url| {
            if url.starts_with(&origin) && matches!(event, wry::PageLoadEvent::Finished) {
                println!("local_document=finished")
            }
        })
        .build(&window)?;
    let until = Instant::now() + Duration::from_secs(12);
    events.run(move |event, _, flow| {
        let _keep_alive = (&view, &window);
        *flow = if smoke {
            ControlFlow::WaitUntil(until)
        } else {
            ControlFlow::Wait
        };
        if (smoke && Instant::now() >= until)
            || matches!(
                event,
                Event::WindowEvent {
                    event: WindowEvent::CloseRequested,
                    ..
                }
            )
        {
            *flow = ControlFlow::Exit;
        }
    });
}
