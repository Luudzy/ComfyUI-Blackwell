//! Optional loopback sd-server adapter. This never runs a Comfy graph or its postprocessing.
use crate::{
    client,
    workflow::{Document, Result, id},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use eframe::egui;
use serde_json::{Value, json};
use std::{io::Write, path::PathBuf, time::Duration};

#[derive(Clone, Copy)]
pub enum Engine {
    Comfy,
    NativeBase(u16),
}

const CHECKPOINT: &str = "One obsession_animaV5turbo";

fn source<'a>(graph: &'a Value, link: &Value, slot: u64) -> Result<(&'a str, &'a Value)> {
    let Some([origin, port]) = link.as_array().map(Vec::as_slice) else {
        return Err("Expected a direct link".into());
    };
    if port.as_u64() != Some(slot) {
        return Err("Wrong output port".into());
    }
    let name = id(origin)?;
    let (key, node) = graph
        .as_object()
        .and_then(|g| g.get_key_value(&name))
        .ok_or("Missing upstream node")?;
    Ok((key, node))
}

fn request(doc: &Document) -> Result<Value> {
    doc.check_conditioning()?;
    let g = doc.prompt.as_ref().ok_or("An API graph is required")?;
    let nodes = g.as_object().ok_or("Expected API nodes")?;
    let mut samplers = nodes.iter().filter(|(_, n)| n["class_type"] == "KSampler");
    let (key, s) = samplers.next().ok_or("No KSampler")?;
    if samplers.next().is_some() {
        return Err("Multiple KSamplers require ComfyUI".into());
    }
    let k = &s["inputs"];
    let (_, latent) = source(g, &k["latent_image"], 0)?;
    let shape = &latent["inputs"];
    if latent["class_type"] != "EmptyLatentImage"
        || shape["batch_size"] != 1
        || shape["width"] != 832
        || shape["height"] != 1216
        || k["denoise"].as_f64() != Some(1.0)
        || k["scheduler"] != "normal"
    {
        return Err("Expected 832 × 1216 text-to-image with the normal schedule".into());
    }
    let decoder = nodes
        .values()
        .find(|n| {
            n["class_type"] == "VAEDecode"
                && source(g, &n["inputs"]["samples"], 0).is_ok_and(|(s, _)| s == key)
        })
        .ok_or("Missing VAE decode")?;
    let (_, vae) = source(g, &decoder["inputs"]["vae"], 0)?;
    if vae["class_type"] != "VAELoader" || vae["inputs"]["vae_name"] != "qwen_image_vae.safetensors"
    {
        return Err("Unexpected Anima VAE".into());
    }
    let (mut origin, mut model) = source(g, &k["model"], 0)?;
    let mut clip = if model["class_type"] == "LoraLoader" {
        Some((origin, 1))
    } else {
        None
    };
    let mut adapters = vec![];
    while model["class_type"] == "LoraLoader" {
        let inp = &model["inputs"];
        let file = inp["lora_name"].as_str().ok_or("LoRA name")?;
        if adapters.len() >= 2
            || !file.ends_with(".safetensors")
            || file.contains(['/', '\\', ':'])
            || file.contains("..")
            || file.chars().any(char::is_control)
            || inp["strength_clip"].as_f64() != Some(0.0)
        {
            return Err("Use ComfyUI for this LoRA chain".into());
        }
        let gain = inp["strength_model"]
            .as_f64()
            .filter(|v| v.abs() <= 4.0)
            .ok_or("LoRA strength")?;
        adapters.push(json!({"path":file,"multiplier":gain}));
        (origin, model) = source(g, &inp["model"], 0)?;
        if model["class_type"] == "LoraLoader" {
            if source(g, &inp["clip"], 1)?.0 != origin {
                return Err("LoRA branches diverge".into());
            }
        } else {
            let (_, loader) = source(g, &inp["clip"], 0)?;
            verify_clip(loader)?;
        }
    }
    if model["class_type"] != "AnimaBoosterLoader"
        || model["inputs"]["model_name"] != format!("{CHECKPOINT}.safetensors")
    {
        return Err("Experimental engine requires the V5 Turbo fixture".into());
    }
    adapters.reverse();
    let mut prompt = |role: &str| -> Result<String> {
        let (_, encoder) = source(g, &k[role], 0)?;
        if encoder["class_type"] != "CLIPTextEncode" {
            return Err("Unsupported conditioning path".into());
        }
        let input = &encoder["inputs"];
        let slot = clip.map_or(0, |v| v.1);
        let (id, up) = source(g, &input["clip"], slot)?;
        if let Some((expected, _)) = clip {
            if id != expected {
                return Err("CLIP sources differ".into());
            }
        } else {
            verify_clip(up)?;
            clip = Some((id, 0));
        }
        let text = input["text"].as_str().ok_or("Static text required")?;
        if text.contains(['<', '>', '{', '}']) || text.contains("sd_cpp_extra_args") {
            return Err("Inline commands and dynamic prompts require ComfyUI".into());
        }
        Ok(text.into())
    };
    let positive = prompt("positive")?;
    let negative = prompt("negative")?;
    let method = match k["sampler_name"].as_str() {
        Some("euler_ancestral") => "euler_a",
        Some("euler") => "euler",
        _ => return Err("Unsupported sampler".into()),
    };
    let seed = k["seed"]
        .as_u64()
        .filter(|&n| n <= i64::MAX as u64)
        .ok_or("Seed cannot fit sd-server without loss")?;
    let steps = k["steps"]
        .as_u64()
        .filter(|n| (1..=100).contains(n))
        .ok_or("Invalid steps")?;
    let cfg = k["cfg"]
        .as_f64()
        .filter(|n| (0.0..=30.0).contains(n))
        .ok_or("Invalid CFG")?;
    Ok(
        json!({"prompt":positive,"negative_prompt":negative,"sampler_name":method,"scheduler":"discrete",
        "width":832,"height":1216,"batch_size":1,"cfg_scale":cfg,"steps":steps,"seed":seed,"lora":adapters}),
    )
}

fn verify_clip(node: &Value) -> Result<()> {
    if node["class_type"] != "CLIPLoader"
        || node["inputs"]["clip_name"] != "qwen_3_06b_base.safetensors"
    {
        return Err("Unexpected Qwen encoder".into());
    }
    Ok(())
}

impl Engine {
    pub fn base_job(self, doc: &Document, destination: PathBuf) -> Result<BaseJob> {
        let Self::NativeBase(port) = self else {
            return Err("Select the local experimental engine first".into());
        };
        if port == 0
            || destination.try_exists()?
            || !destination
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        {
            return Err("Choose a new PNG file and a valid local port".into());
        }
        Ok(BaseJob {
            port,
            params: request(doc)?,
            destination,
        })
    }
}

pub struct BaseJob {
    port: u16,
    params: Value,
    destination: PathBuf,
}
impl BaseJob {
    pub async fn execute(self) -> Result<egui::ColorImage> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(300))
            .build()?;
        let url = format!("http://127.0.0.1:{}/sdapi/v1", self.port);
        let get = http.get(format!("{url}/options")).send().await?;
        let info: Value = serde_json::from_slice(&client::bytes(get, 1 << 20).await?)?;
        if info["sd_model_checkpoint"] != CHECKPOINT {
            return Err("sd-server does not report the expected V5 checkpoint".into());
        }
        let reply = http
            .post(format!("{url}/txt2img"))
            .json(&self.params)
            .send()
            .await?;
        let bytes = client::bytes(reply, 24 << 20).await?;
        tokio::task::spawn_blocking(move || -> Result<_> {
            let json: Value = serde_json::from_slice(&bytes)?;
            let Some([image]) = json["images"].as_array().map(Vec::as_slice) else {
                return Err("Expected one result".into());
            };
            let raw = STANDARD.decode(image.as_str().ok_or("Expected PNG payload")?)?;
            let reader = png::Decoder::new(raw.as_slice()).read_info()?;
            if reader.info().size() != (832, 1216) {
                return Err("Unexpected base image dimensions".into());
            }
            let thumb = client::decode(&raw, 768)?;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(self.destination)?;
            file.write_all(&raw)?;
            file.sync_all()?;
            Ok(thumb)
        })
        .await?
    }
}
