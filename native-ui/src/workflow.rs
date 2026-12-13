use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{BufReader, Write},
    path::Path,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const LIMIT: u64 = 64 << 20;

#[derive(Default)]
pub struct Document {
    pub workflow: Option<Value>,
    pub prompt: Option<Value>,
}

pub struct Node {
    pub id: String,
    pub kind: String,
    pub pos: [f32; 2],
}
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub slot: String,
}
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}
fn id(v: &Value) -> Result<String> {
    match v {
        Value::Number(n) if n.is_u64() || n.is_i64() => Ok(n.to_string()),
        Value::String(s) if !s.is_empty() => Ok(s.clone()),
        _ => Err("Invalid graph identifier".into()),
    }
}
fn pair(value: &Value) -> Option<[f32; 2]> {
    let a = value.get(0).or_else(|| value.get("0"))?.as_f64()? as f32;
    let b = value.get(1).or_else(|| value.get("1"))?.as_f64()? as f32;
    (a.is_finite() && b.is_finite()).then_some([a, b])
}
fn validate_prompt(v: &Value) -> Result<()> {
    let nodes = v.as_object().ok_or("Expected a prompt object")?;
    if nodes.is_empty()
        || nodes
            .values()
            .any(|n| !n["class_type"].is_string() || !n["inputs"].is_object())
    {
        return Err("Use a ComfyUI API graph or a frontend workflow".into());
    }
    Ok(())
}
impl Document {
    pub fn load(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        if f.metadata()?.len() > LIMIT {
            return Err("Input exceeds 64 MiB".into());
        }
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png"))
        {
            let mut reader = png::Decoder::new(BufReader::new(f)).read_info()?;
            reader.finish()?;
            let info = reader.info();
            let mut doc = Self::default();
            let mut add = |key: &str, text: String| -> Result<()> {
                let dst = match key {
                    "workflow" => &mut doc.workflow,
                    "prompt" => &mut doc.prompt,
                    _ => return Ok(()),
                };
                if dst.is_some() {
                    return Err("Duplicate PNG graph metadata".into());
                }
                *dst = Some(serde_json::from_str(&text)?);
                Ok(())
            };
            for c in &info.uncompressed_latin1_text {
                add(&c.keyword, c.text.clone())?
            }
            for c in &info.compressed_latin1_text {
                if matches!(c.keyword.as_str(), "workflow" | "prompt") {
                    add(&c.keyword, c.get_text()?)?
                }
            }
            for c in &info.utf8_text {
                if matches!(c.keyword.as_str(), "workflow" | "prompt") {
                    add(&c.keyword, c.get_text()?)?
                }
            }
            if let Some(v) = &doc.prompt {
                validate_prompt(v)?
            }
            doc.graph()?;
            Ok(doc)
        } else {
            Self::from_json(serde_json::from_slice(&fs::read(path)?)?)
        }
    }
    pub fn from_json(v: Value) -> Result<Self> {
        let doc = if v["nodes"].is_array() {
            Self {
                workflow: Some(v),
                prompt: None,
            }
        } else {
            validate_prompt(&v)?;
            Self {
                workflow: None,
                prompt: Some(v),
            }
        };
        doc.graph()?;
        Ok(doc)
    }
    pub fn export(&self, path: &Path, api: bool) -> Result<()> {
        let data = if api { &self.prompt } else { &self.workflow }
            .as_ref()
            .ok_or("Graph unavailable")?;
        let bytes = serde_json::to_vec_pretty(data)?;
        let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
    pub fn payload(&self, client: &str, job: &str) -> Result<Value> {
        let prompt = self
            .prompt
            .as_ref()
            .ok_or("Export API JSON in the original frontend before running this workflow")?;
        let mut req = json!({"prompt":prompt,"client_id":client,"prompt_id":job});
        if let Some(w) = &self.workflow {
            req["extra_data"] = json!({"extra_pnginfo":{"workflow":w}});
        }
        Ok(req)
    }
    pub fn move_node(&mut self, index: usize, pos: [f32; 2]) {
        if let Some(w) = self.workflow.as_mut() {
            let p = &mut w["nodes"][index]["pos"];
            if p.is_object() {
                p["0"] = json!(pos[0]);
                p["1"] = json!(pos[1])
            } else if p.as_array().is_some_and(|v| v.len() >= 2) {
                p[0] = json!(pos[0]);
                p[1] = json!(pos[1])
            } else {
                *p = json!(pos)
            }
        }
    }
    pub fn graph(&self) -> Result<Graph> {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let mut index = HashMap::new();
        let mut insert = |id: String, kind: &Value, pos: Option<[f32; 2]>| -> Result<()> {
            let i = nodes.len();
            if index.insert(id.clone(), i).is_some() {
                return Err("Ambiguous node ID".into());
            }
            nodes.push(Node {
                id,
                kind: kind.as_str().unwrap_or("Unknown").to_owned(),
                pos: pos.unwrap_or([(i % 5) as f32 * 264., (i / 5) as f32 * 164.]),
            });
            Ok(())
        };
        if let Some(w) = &self.workflow {
            let list = w["nodes"].as_array().ok_or("Missing frontend nodes")?;
            for n in list {
                insert(id(&n["id"])?, &n["type"], pair(&n["pos"]))?
            }
            for l in w["links"].as_array().into_iter().flatten() {
                let (a, b, slot) = if l.is_array() {
                    (&l[1], &l[3], &l[4])
                } else {
                    (&l["origin_id"], &l["target_id"], &l["target_slot"])
                };
                if let (Some(&from), Some(&to)) = (index.get(&id(a)?), index.get(&id(b)?)) {
                    let name = slot
                        .as_u64()
                        .and_then(|s| list[to]["inputs"].get(s as usize))
                        .and_then(|v| v["name"].as_str())
                        .unwrap_or("");
                    edges.push(Edge {
                        from,
                        to,
                        slot: name.to_owned(),
                    });
                }
            }
        } else {
            let map = self
                .prompt
                .as_ref()
                .and_then(Value::as_object)
                .ok_or("No workflow or prompt in file")?;
            for (key, n) in map {
                insert(key.clone(), &n["class_type"], None)?;
            }
            for (key, n) in map {
                for (name, v) in n["inputs"].as_object().ok_or("Missing inputs")? {
                    if let Some([a, b]) = v.as_array().map(Vec::as_slice) {
                        if b.is_u64()
                            && let Ok(src) = id(a)
                            && let Some(&from) = index.get(&src)
                        {
                            edges.push(Edge {
                                from,
                                to: index[key],
                                slot: name.clone(),
                            })
                        }
                    }
                }
            }
        }
        Ok(Graph { nodes, edges })
    }
}
impl Graph {
    // Walk upstream from the actual consumer ports. Keep direct and shared encoders distinct.
    pub fn encoders(&self, start: usize, role: &str) -> Vec<&str> {
        let mut queue: Vec<_> = self
            .edges
            .iter()
            .filter(|e| e.to == start && e.slot == role)
            .map(|e| e.from)
            .collect();
        let mut seen = HashSet::new();
        let mut names = Vec::new();
        while let Some(i) = queue.pop() {
            if !seen.insert(i) {
                continue;
            }
            if self.nodes[i].kind.starts_with("CLIPTextEncode") {
                names.push(self.nodes[i].id.as_str());
                continue;
            }
            queue.extend(
                self.edges
                    .iter()
                    .filter(|e| {
                        e.to == i
                            && (!matches!(e.slot.as_str(), "negative" | "positive")
                                || e.slot == role)
                    })
                    .map(|e| e.from),
            );
        }
        names.sort_unstable();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indirect_shared_ports_and_unknown_data() -> Result<()> {
        let v = json!({"n":{"class_type":"CLIPTextEncode","inputs":{"text":"neg"}},
        "99":{"class_type":"CLIPTextEncode","inputs":{"text":"pos"}},
        "x":{"class_type":"CLIPTextEncode","inputs":{"text":"pos2"}},
        "m":{"class_type":"ConditioningCombine","inputs":{"a":["x",0],"b":["99",0]}},
        "0":{"class_type":"KSampler","inputs":{"positive":["m",0],"negative":["n",0]},"future":{"a":2}},
        "eyes":{"class_type":"FaceDetailer","inputs":{"positive":["m",0],"negative":["n",0]}}});
        let doc = Document::from_json(v.clone())?;
        let graph = doc.graph()?;
        for i in [4, 5] {
            assert_eq!(graph.encoders(i, "positive"), ["99", "x"]);
            assert_eq!(graph.encoders(i, "negative"), ["n"]);
        }
        assert_eq!(doc.payload("a", "b")?["prompt"], v);
        Ok(())
    }
    #[test]
    fn frontend_round_trip_and_explicit_execution_boundary() -> Result<()> {
        let v = json!({"nodes":[{"id":-3,"type":"CLIPTextEncode","pos":{"0":4,"1":5,"z":7},"widgets_values":["x"]},
        {"id":"a","type":"KSampler","inputs":[{"name":"positive"}]}],
        "links":[[1,-3,0,"a",0,"CONDITIONING"]],"reroutes":[{"id":7}],"definitions":{"subgraphs":[{"a":true}]},
        "extra":{"extension":[1,2]},"groups":[{}]});
        let mut doc = Document::from_json(v.clone())?;
        assert!(doc.payload("x", "y").is_err());
        assert_eq!(doc.graph()?.encoders(1, "positive"), ["-3"]);
        let file = std::env::temp_dir().join(format!("{}.json", uuid::Uuid::new_v4()));
        doc.export(&file, false)?;
        assert!(doc.export(&file, false).is_err());
        assert_eq!(Document::load(&file)?.workflow, Some(v));
        fs::remove_file(file)?;
        doc.move_node(0, [14., 15.]);
        assert_eq!(doc.workflow.unwrap()["nodes"][0]["pos"]["z"], 7);
        Ok(())
    }
}
