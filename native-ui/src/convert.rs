//! Compile only widget layouts we understand. The backend still validates the prompt.
use crate::workflow::{Result, id};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

// Slots are from the installed frontend's widget serialization, independent of node IDs.
// Unrecognized layouts continue to use the original UI.
fn widgets(kind: &str) -> Option<&'static [&'static str]> {
    Some(match kind {
        "EmptyImage" => &["width", "height", "batch_size", "color"],
        "EmptyLatentImage" | "EmptySD3LatentImage" => &["width", "height", "batch_size"],
        "SaveImage" => &["filename_prefix"],
        "CLIPLoader" => &["clip_name", "type", "device"],
        "VAELoader" => &["vae_name"],
        "UNETLoader" => &["unet_name", "weight_dtype"],
        "CheckpointLoaderSimple" => &["ckpt_name"],
        "ModelSamplingAuraFlow" => &["shift"],
        "KSampler" => &[
            "seed",
            "@after",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
        ],
        "CLIPTextEncode" => &["text"],
        "LoraLoader" => &["lora_name", "strength_model", "strength_clip"],
        "UpscaleModelLoader" => &["model_name"],
        "VAEDecode"
        | "VAEEncode"
        | "ImageUpscaleWithModel"
        | "PreviewImage"
        | "ConditioningCombine"
        | "ConditioningConcat"
        | "ConditioningZeroOut" => &[],
        _ => return None,
    })
}

struct Link {
    origin: String,
    slot: u64,
    target: String,
    input: usize,
}
fn link(v: &Value) -> Result<(String, Link)> {
    let get = |n: usize, k: &str| if v.is_array() { &v[n] } else { &v[k] };
    Ok((
        id(get(0, "id"))?,
        Link {
            origin: id(get(1, "origin_id"))?,
            slot: get(2, "origin_slot")
                .as_u64()
                .ok_or("Missing source slot")?,
            target: id(get(3, "target_id"))?,
            input: usize::try_from(
                get(4, "target_slot")
                    .as_u64()
                    .ok_or("Missing target slot")?,
            )?,
        },
    ))
}

pub fn prompt(w: &Value, catalog: &Value) -> Result<Value> {
    let list = w["nodes"].as_array().ok_or("Missing graph")?;
    let mut nodes = HashMap::new();
    for node in list {
        if node.get("mode").is_some_and(|m| *m != 0) {
            return Err("Muted or bypassed nodes require the original frontend".into());
        }
        if nodes.insert(id(&node["id"])?, node).is_some() {
            return Err("Duplicate node".into());
        }
    }
    let mut links = HashMap::new();
    for value in w["links"].as_array().ok_or("Missing links")? {
        let (key, l) = link(value)?;
        let dest = nodes.get(&l.target).ok_or("Missing target")?;
        if !nodes.contains_key(&l.origin) || id(&dest["inputs"][l.input]["link"])? != key {
            return Err("Connection disagrees with its input".into());
        }
        if links.insert(key, l).is_some() {
            return Err("Duplicate link".into());
        }
    }
    let mut out = json!({});
    for node in list {
        let key = id(&node["id"])?;
        let kind = node["type"].as_str().ok_or("Missing type")?;
        if kind == "Reroute" {
            continue;
        }
        let names = widgets(kind)
            .ok_or_else(|| format!("{kind} needs its original widget implementation"))?;
        let info = &catalog[kind]["input"];
        let required = info["required"]
            .as_object()
            .ok_or_else(|| format!("No backend schema for {kind}"))?;
        let input_known =
            |name: &str| required.contains_key(name) || info["optional"].get(name).is_some();
        let mut inputs = json!({});
        let values = match node.get("widgets_values") {
            Some(Value::Array(a)) => a.as_slice(),
            None | Some(Value::Null) => &[],
            _ => return Err("Unsupported widget encoding".into()),
        };
        if names.len() != values.len() {
            return Err(format!("Unexpected {kind} widget count").into());
        }
        for (&name, value) in names.iter().zip(values) {
            if name == "@after" {
                if value != "fixed" {
                    return Err("Changing seeds require the original frontend".into());
                }
                continue;
            }
            if !input_known(name) || !(value.is_number() || value.is_boolean() || value.is_string())
            {
                return Err(format!("Unsupported {kind}.{name}").into());
            }
            if name == "text"
                && value
                    .as_str()
                    .is_some_and(|s| s.contains('{') || s.contains("/*") || s.contains("//"))
            {
                return Err("Dynamic prompts require the original frontend".into());
            }
            inputs[name] = value.clone();
        }
        for (i, input) in node["inputs"].as_array().into_iter().flatten().enumerate() {
            if input["link"].is_null() {
                continue;
            }
            let name = input["name"].as_str().ok_or("Unnamed input")?;
            if !input_known(name) || inputs.get(name).is_some() {
                return Err("Unknown or duplicate socket".into());
            }
            let mut edge = links
                .get(&id(&input["link"])?)
                .ok_or("Missing connection")?;
            if edge.target != key || edge.input != i {
                return Err("Target mismatch".into());
            }
            let mut seen = HashSet::new();
            while nodes[&edge.origin]["type"] == "Reroute" {
                if edge.slot != 0 || !seen.insert(&edge.origin) {
                    return Err("Invalid reroute chain".into());
                }
                let route = &nodes[&edge.origin]["inputs"];
                let next = links
                    .get(&id(&route[0]["link"])?)
                    .ok_or("Missing reroute input")?;
                if next.target != edge.origin || next.input != 0 {
                    return Err("Inconsistent reroute".into());
                }
                edge = next;
            }
            let source = nodes[&edge.origin]["type"]
                .as_str()
                .ok_or("Invalid source")?;
            if catalog[source]["output"].get(edge.slot as usize).is_none() {
                return Err("Unknown source slot".into());
            }
            inputs[name] = json!([edge.origin, edge.slot]);
        }
        if required.keys().any(|name| inputs.get(name).is_none()) {
            return Err(format!("Missing required {kind} input").into());
        }
        out[key] = json!({"class_type":kind,"inputs":inputs});
    }
    if out.as_object().unwrap().is_empty() {
        return Err("No executable nodes".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Value, Value) {
        let graph = json!({"nodes":[
            {"id":750,"type":"CLIPTextEncode","inputs":[],"widgets_values":["positive"]},
            {"id":2,"type":"CLIPTextEncode","inputs":[],"widgets_values":["negative"]},
            {"id":"wire","type":"Reroute","inputs":[{"link":"up"}]},
            {"id":"k","type":"KSampler","widgets_values":[42,"fixed",20,4.5,"euler","normal",1],
             "inputs":[{"name":"negative","link":8},{"name":"positive","link":3}]}],
            "links":[{"id":"up","origin_id":750,"origin_slot":0,"target_id":"wire","target_slot":0},
                     [8,2,0,"k",0,"CONDITIONING"],[3,"wire",0,"k",1,"CONDITIONING"]]});
        let catalog = json!({"CLIPTextEncode":{"input":{"required":{"text":["STRING"]}},"output":["CONDITIONING"]},
            "KSampler":{"input":{"required":{"negative":[],"positive":[],"seed":[],"steps":[],"cfg":[],
                         "sampler_name":[],"scheduler":[],"denoise":[]}}}});
        (graph, catalog)
    }
    #[test]
    fn named_ports_win_over_id_or_position() -> Result<()> {
        let (w, c) = fixture();
        let api = prompt(&w, &c)?;
        assert_eq!(api["k"]["inputs"]["positive"], json!(["750", 0]));
        assert_eq!(api["k"]["inputs"]["negative"], json!(["2", 0]));
        assert_eq!(api["k"]["inputs"]["steps"], 20);
        assert!(api.get("wire").is_none());
        Ok(())
    }
    #[test]
    fn unsupported_semantics_and_mismatches_are_not_guessed() {
        for (path, value) in [
            ("/nodes/3/widgets_values/1", json!("randomize")),
            ("/nodes/3/type", json!("CustomSampler")),
            ("/nodes/0/widgets_values/0", json!("{blue|red}")),
            ("/links/2/4", json!(0)),
            ("/links/1/1", json!(777)),
            ("/nodes/2/inputs/0/link", json!(3)),
        ] {
            let (mut w, c) = fixture();
            *w.pointer_mut(path).unwrap() = value;
            assert!(prompt(&w, &c).is_err(), "{path}");
        }
    }
}
