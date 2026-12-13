//! Step presets for one unambiguous, connected two-detector pipeline.
use crate::{
    convert::widgets,
    workflow::{Document, id},
};
use serde_json::{Value, json};

pub const QUALITY: [u64; 3] = [30, 24, 16];
pub const DAILY: [u64; 3] = [20, 16, 10];

#[derive(Clone)]
pub struct Steps {
    ids: [String; 3],
    slots: [Option<(usize, usize)>; 3],
    pub before: [u64; 3],
}

fn source(graph: &Value, node: &str, input: &str, kind: &str) -> Option<String> {
    let [from, slot] = graph[node]["inputs"][input].as_array()?.as_slice() else {
        return None;
    };
    let key = id(from).ok()?;
    (slot.as_u64() == Some(0) && graph[&key]["class_type"] == kind).then_some(key)
}

fn detector(graph: &Value, key: &str) -> Option<String> {
    let bbox = source(graph, key, "bbox_detector", "UltralyticsDetectorProvider")?;
    let name = graph[bbox]["inputs"]["model_name"].as_str()?;
    Some(name.rsplit(['/', '\\']).next()?.to_ascii_lowercase())
}

impl Steps {
    pub fn detect(doc: &Document) -> Option<Self> {
        let g = doc.prompt.as_ref()?;
        let mut face = None;
        let mut eye = None;
        let mut samplers = 0;
        for (key, n) in g.as_object()? {
            match n["class_type"].as_str()? {
                "KSampler" => samplers += 1,
                "FaceDetailer" => match detector(g, key)?.as_str() {
                    "face_yolov8m.pt" if face.is_none() => face = Some(key.clone()),
                    "eye_yolov8s.pt" if eye.is_none() => eye = Some(key.clone()),
                    _ => return None,
                },
                "EyeDetailer" | "KSamplerAdvanced" => return None,
                _ => {}
            }
        }
        let (face, eye) = (face?, eye?);
        if samplers != 1 || source(g, &eye, "image", "FaceDetailer")? != face {
            return None;
        }
        let decode = source(g, &face, "image", "VAEDecode")?;
        let k = source(g, &decode, "samples", "KSampler")?;
        let ids = [k, face, eye];
        let mut slots = [None; 3];
        let mut before = [0; 3];
        for (j, key) in ids.iter().enumerate() {
            before[j] = g[key]["inputs"]["steps"].as_u64()?;
            if let Some(ui) = &doc.workflow {
                let (i, node) = ui["nodes"]
                    .as_array()?
                    .iter()
                    .enumerate()
                    .find(|(_, n)| id(&n["id"]).ok().as_ref() == Some(key))?;
                if node["type"] != g[key]["class_type"]
                    || node["inputs"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|v| v["name"] == "steps" && !v["link"].is_null())
                {
                    return None;
                }
                let values = node["widgets_values"].as_array()?;
                let names = widgets(node["type"].as_str()?, values.len())?;
                let j_step = names.iter().position(|s| *s == "steps")?;
                if names.len() != values.len()
                    || values[j_step].as_u64() != Some(before[j])
                    || values[names.iter().position(|s| *s == "@after")?] != "fixed"
                {
                    return None;
                }
                slots[j] = Some((i, j_step));
            }
        }
        Some(Self { ids, slots, before })
    }

    pub fn apply(&self, doc: &mut Document, values: [u64; 3]) {
        // The edit stack is cleared on document replacement.
        for (j, steps) in values.into_iter().enumerate() {
            doc.prompt.as_mut().unwrap()[&self.ids[j]]["inputs"]["steps"] = json!(steps);
            if let Some((i, k)) = self.slots[j] {
                doc.workflow.as_mut().unwrap()["nodes"][i]["widgets_values"][k] = json!(steps);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn graph() -> Value {
        json!({
        "03":{"class_type":"FaceDetailer","inputs":{"steps":16,"bbox_detector":["e",0],"image":["z",0]}},
        "e":{"class_type":"UltralyticsDetectorProvider","inputs":{"model_name":"bbox/eye_yolov8s.pt"}},
        "7":{"class_type":"KSampler","inputs":{"steps":30,"cfg":4.5,"seed":123}},
        "d":{"class_type":"VAEDecode","inputs":{"samples":["7",0]}},
        "z":{"class_type":"FaceDetailer","inputs":{"image":["d",0],"steps":24,"bbox_detector":["f",0]}},
        "f":{"class_type":"UltralyticsDetectorProvider","inputs":{"model_name":"bbox\\face_yolov8m.pt"}}
        })
    }
    #[test]
    fn preset_changes_only_three_counts_and_is_reversible() {
        let original = graph();
        let mut doc = Document::from_json(original.clone()).unwrap();
        let steps = Steps::detect(&doc).unwrap();
        assert_eq!(steps.before, QUALITY);
        steps.apply(&mut doc, DAILY);
        let mut expected = original.clone();
        for (key, n) in [("7", 20), ("z", 16), ("03", 10)] {
            expected[key]["inputs"]["steps"] = json!(n);
        }
        assert_eq!(doc.prompt.as_ref(), Some(&expected));
        steps.apply(&mut doc, steps.before);
        assert_eq!(doc.prompt, Some(original));
    }
    #[test]
    fn refuse_ambiguous_or_linked_steps() {
        for (key, name, value) in [
            ("03", "image", json!(["d", 0])),
            ("e", "model_name", json!("unknown.pt")),
            ("z", "steps", json!(["provider", 0])),
            ("z", "bbox_detector", json!(["e", 0])),
        ] {
            let mut v = graph();
            v[key]["inputs"][name] = value;
            assert!(Steps::detect(&Document::from_json(v).unwrap()).is_none());
        }
    }
    #[test]
    fn fixed_ui_and_api_stay_in_sync() {
        let mut doc = Document::from_json(graph()).unwrap();
        let mut nodes = Vec::new();
        for (key, kind, count) in [
            ("z", "FaceDetailer", 24),
            ("03", "FaceDetailer", 16),
            ("7", "KSampler", 30),
        ] {
            let names = widgets(kind, 0).unwrap();
            let values = names
                .iter()
                .map(|k| match *k {
                    "steps" => json!(count),
                    "@after" => json!("fixed"),
                    _ => Value::Null,
                })
                .collect::<Vec<_>>();
            nodes.push(json!({"type":kind,"id":key,"widgets_values":values,"extra":true}));
        }
        doc.workflow = Some(json!({"nodes":nodes,"links":[]}));
        let snapshot = doc.workflow.clone();
        let steps = Steps::detect(&doc).unwrap();
        steps.apply(&mut doc, DAILY);
        assert_eq!(Steps::detect(&doc).unwrap().before, DAILY);
        steps.apply(&mut doc, steps.before);
        assert_eq!(doc.workflow, snapshot);
        doc.workflow.as_mut().unwrap()["nodes"][2]["widgets_values"][1] = json!("randomize");
        assert!(Steps::detect(&doc).is_none());
    }
}
