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
    output: u64,
    pub to: usize,
    pub slot: String,
}
pub struct Graph {
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}
pub(crate) fn id(v: &Value) -> Result<String> {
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
    pub fn compile(&mut self, catalog: &Value) -> Result<()> {
        if self.prompt.is_none()
            && let Some(w) = &self.workflow
        {
            self.prompt = Some(crate::convert::prompt(w, catalog)?);
        }
        Ok(())
    }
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
        if api {
            self.check_conditioning()?;
        }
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
        self.check_conditioning()?;
        let mut req = json!({"prompt":prompt,"client_id":client,"prompt_id":job});
        if let Some(w) = &self.workflow {
            req["extra_data"] = json!({"extra_pnginfo":{"workflow":w}});
        }
        Ok(req)
    }

    pub(crate) fn check_conditioning(&self) -> Result<()> {
        let api = self.project(false)?;
        for edge in &api.edges {
            if matches!(edge.slot.as_str(), "positive" | "negative") {
                api.encoders(edge.to, &edge.slot)?;
            }
        }
        if let (Some(w), Some(prompt)) = (&self.workflow, &self.prompt) {
            let view = self.graph()?;
            let indices: HashMap<_, _> = api
                .nodes
                .iter()
                .enumerate()
                .map(|(i, n)| (n.id.as_str(), i))
                .collect();
            for (i, node) in view.nodes.iter().enumerate() {
                let Some(&j) = indices.get(node.id.as_str()) else {
                    continue;
                };
                if node.kind == "CLIPTextEncode"
                    && let Some(text) = w["nodes"][i]["widgets_values"][0].as_str()
                    && let Some(saved) = prompt[&node.id]["inputs"]["text"].as_str()
                    && !view.edges.iter().any(|e| e.to == i && e.slot == "text")
                    && text != saved
                    && !text.contains(['{', '}'])
                    && !text.contains("//")
                    && !text.contains("/*")
                {
                    return Err(format!(
                        "Static encoder text mismatch at {}. Review in original UI.",
                        node.id
                    )
                    .into());
                }
                for port in ["positive", "negative"] {
                    let expected = view.encoders(i, port)?;
                    let actual = api.encoders(j, port)?;
                    if !expected.is_empty() && !actual.is_empty() && expected != actual {
                        return Err(format!(
                            "Conditioning mismatch at {} ({port}). Review in original UI.",
                            node.id
                        )
                        .into());
                    }
                }
            }
        }
        Ok(())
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
        self.project(self.workflow.is_some())
    }
    fn project(&self, frontend: bool) -> Result<Graph> {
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
        if frontend {
            let w = self.workflow.as_ref().ok_or("No frontend graph")?;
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
                        output: if l.is_array() {
                            l[2].as_u64()
                        } else {
                            l["origin_slot"].as_u64()
                        }
                        .unwrap_or(0),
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
                    if let Some([a, b]) = v.as_array().map(Vec::as_slice)
                        && b.is_u64()
                        && let Ok(src) = id(a)
                        && let Some(&from) = index.get(&src)
                    {
                        edges.push(Edge {
                            from,
                            output: b.as_u64().unwrap(),
                            to: index[key],
                            slot: name.clone(),
                        })
                    }
                }
            }
        }
        let mut graph = Graph { nodes, edges };
        if !frontend {
            graph.layout();
        }
        Ok(graph)
    }
}
impl Graph {
    pub fn compatible(&self, catalog: &Value, dest: usize, slot: &str) -> Vec<(usize, usize)> {
        let schema = &catalog[&self.nodes[dest].kind]["input"];
        let Some(target) = schema["required"]
            .get(slot)
            .or_else(|| schema["optional"].get(slot))
            .and_then(|v| v.get(0))
            .and_then(Value::as_str)
        else {
            return Vec::new();
        };
        if matches!(target, "*" | "COMBO" | "") {
            return Vec::new();
        }
        let mut downstream = vec![Vec::new(); self.nodes.len()];
        for edge in &self.edges {
            downstream[edge.from].push(edge.to)
        }
        let mut exclude = HashSet::new();
        let mut queue = vec![dest];
        while let Some(i) = queue.pop() {
            if exclude.insert(i) {
                queue.extend(&downstream[i])
            }
        }
        let mut available = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if exclude.contains(&i) {
                continue;
            }
            let desc = &catalog[&node.kind];
            for (port, value) in desc["output"].as_array().into_iter().flatten().enumerate() {
                if value == target
                    && desc["output_is_list"].get(port).and_then(Value::as_bool) != Some(true)
                {
                    available.push((i, port))
                }
            }
        }
        available
    }

    fn layout(&mut self) {
        // API graphs carry no coordinates. Topological columns are view state only.
        let n = self.nodes.len();
        let mut degree = vec![0usize; n];
        let mut out = vec![Vec::new(); n];
        for e in &self.edges {
            degree[e.to] += 1;
            out[e.from].push(e.to)
        }
        let mut ready: std::collections::VecDeque<_> = (0..n).filter(|&i| degree[i] == 0).collect();
        let mut depth = vec![0usize; n];
        let mut counts = vec![0usize; n + 1];
        while let Some(i) = ready.pop_front() {
            counts[depth[i]] += 1;
            for &j in &out[i] {
                depth[j] = depth[j].max(depth[i] + 1);
                degree[j] -= 1;
                if degree[j] == 0 {
                    ready.push_back(j)
                }
            }
        }
        if degree.iter().any(|&d| d != 0) {
            return;
        }
        let mut rows = vec![0; n + 1];
        for (i, node) in self.nodes.iter_mut().enumerate() {
            let col = depth[i];
            node.pos = [
                col as f32 * 288.,
                (rows[col] as f32 - 0.5 * counts[col] as f32) * 172.,
            ];
            rows[col] += 1;
        }
    }
    // Walk upstream from the actual consumer ports. Keep direct and shared encoders distinct.
    pub fn encoders(&self, start: usize, role: &str) -> Result<Vec<&str>> {
        let mut queue: Vec<_> = self
            .edges
            .iter()
            .filter(|e| e.to == start && e.slot == role)
            .collect();
        let mut seen = HashSet::new();
        let mut names = Vec::new();
        while let Some(edge) = queue.pop() {
            let i = edge.from;
            if !seen.insert((i, edge.output)) {
                continue;
            }
            let kind = self.nodes[i].kind.as_str();
            if matches!(kind, "ControlNetApplyAdvanced" | "InpaintModelConditioning")
                && edge.output != u64::from(role == "negative")
            {
                return Err(
                    format!("Crossed {role} conditioning output at {}", self.nodes[i].id).into(),
                );
            }
            if kind.starts_with("CLIPTextEncode") {
                if edge.output != 0 {
                    return Err("Unknown text encoder output".into());
                }
                names.push(self.nodes[i].id.as_str());
                continue;
            }
            queue.extend(self.edges.iter().filter(|e| {
                e.to == i
                    && (e.slot == role
                        || e.slot.starts_with("conditioning")
                        || kind == "Reroute"
                        || kind == "ConditioningCombine")
            }));
        }
        names.sort_unstable();
        Ok(names)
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
            assert_eq!(graph.encoders(i, "positive")?, ["99", "x"]);
            assert_eq!(graph.encoders(i, "negative")?, ["n"]);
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
        assert_eq!(doc.graph()?.encoders(1, "positive")?, ["-3"]);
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

#[cfg(test)]
mod dual_document {
    use super::*;
    #[test]
    fn png_workflow_and_prompt_must_agree_on_roles() -> Result<()> {
        let ui = json!({"nodes":[{"id":99,"type":"CLIPTextEncode"},{"id":5,"type":"CLIPTextEncode"},
            {"id":"sampler","type":"KSampler","inputs":[{"name":"negative"},{"name":"positive"}]}],
            "links":[{"id":80,"origin_id":5,"target_id":"sampler","target_slot":0},
            {"id":11,"origin_id":99,"target_id":"sampler","target_slot":1}],"extra":{"custom":[2,4]}});
        let api = json!({"99":{"class_type":"CLIPTextEncode","inputs":{"text":"subject"}},
            "5":{"class_type":"CLIPTextEncode","inputs":{"text":"artifacts"}},
            "sampler":{"class_type":"KSampler","inputs":{"negative":["5",0],"positive":["99",0]}}});
        let file = std::env::temp_dir().join(format!("{}.png", uuid::Uuid::new_v4()));
        {
            let mut e = png::Encoder::new(File::create_new(&file)?, 1, 1);
            e.add_text_chunk("prompt".to_string(), api.to_string())?;
            e.add_itxt_chunk("workflow".to_string(), ui.to_string())?;
            let mut w = e.write_header()?;
            w.write_image_data(&[0])?;
        }
        let mut doc = Document::load(&file)?;
        fs::remove_file(file)?;
        let body = doc.payload("client", "key")?;
        assert_eq!(body["prompt"], api);
        assert_eq!(body["extra_data"]["extra_pnginfo"]["workflow"], ui);
        doc.prompt.as_mut().unwrap()["sampler"]["inputs"] =
            json!({"positive":["5",0],"negative":["99",0]});
        assert!(doc.payload("client", "other").is_err());
        Ok(())
    }
    #[test]
    fn actual_default_frontend_graph_is_lossless() -> Result<()> {
        let text = include_str!("../../default_workflow.json");
        let v: Value = serde_json::from_str(text)?;
        let doc = Document::from_json(v.clone())?;
        let graph = doc.graph()?;
        assert_eq!(graph.nodes.len(), v["nodes"].as_array().unwrap().len());
        assert_eq!(graph.edges.len(), v["links"].as_array().unwrap().len());
        let sampler = graph
            .nodes
            .iter()
            .position(|n| n.kind == "KSampler")
            .unwrap();
        let pos = graph.encoders(sampler, "positive")?;
        let neg = graph.encoders(sampler, "negative")?;
        assert_eq!((pos.len(), neg.len()), (1, 1));
        assert_ne!(pos, neg);
        let file = std::env::temp_dir().join(format!("{}.json", uuid::Uuid::new_v4()));
        doc.export(&file, false)?;
        let again = Document::load(&file)?;
        fs::remove_file(file)?;
        assert_eq!(again.workflow, Some(v));
        Ok(())
    }
}

#[cfg(test)]
mod sockets {
    use super::*;
    #[test]
    fn filter_outputs_by_schema_and_cycles() -> Result<()> {
        let doc = Document::from_json(json!({
            "left":{"class_type":"Text","inputs":{}},
            "right":{"class_type":"Mix","inputs":{}},
            "use":{"class_type":"Mid","inputs":{"positive":["left",0]}},
            "next":{"class_type":"Text","inputs":{"cond":["use",0]}},
            "last":{"class_type":"Text","inputs":{"cond":["next",0]}},
            "list":{"class_type":"List","inputs":{}}
        }))?;
        let catalog = json!({
            "Text":{"output":["CONDITIONING"]},
            "Mix":{"output":["MODEL","CONDITIONING"]},
            "Mid":{"output":["CONDITIONING"],"input":{"required":{"positive":["CONDITIONING"]}}},
            "List":{"output":["CONDITIONING"],"output_is_list":[true]}
        });
        let graph = doc.graph()?;
        assert_eq!(
            graph.compatible(&catalog, 2, "positive"),
            vec![(0, 0), (1, 1)]
        );
        assert!(graph.compatible(&catalog, 2, "unknown").is_empty());
        Ok(())
    }
}

#[cfg(test)]
mod conditioning {
    use super::*;

    #[test]
    fn detect_text_mismatch_even_if_encoder_ids_are_unchanged() -> Result<()> {
        let doc = Document {
            workflow: Some(
                json!({"nodes":[{"id":"a","type":"CLIPTextEncode","widgets_values":["synthetic subject"]}],"links":[]}),
            ),
            prompt: Some(json!({"a":{"class_type":"CLIPTextEncode","inputs":{"text":"blurry"}}})),
        };
        assert!(doc.payload("x", "y").is_err());
        Ok(())
    }

    #[test]
    fn paired_outputs_retain_polarity_across_reroute() -> Result<()> {
        let mut doc = Document::from_json(json!({
            "a":{"class_type":"CLIPTextEncode","inputs":{"text":"synthetic subject"}},
            "b":{"class_type":"CLIPTextEncode","inputs":{"text":"blurry"}},
            "pair":{"class_type":"ControlNetApplyAdvanced","inputs":{"negative":["b",0],"positive":["a",0]}},
            "r":{"class_type":"Reroute","inputs":{"in":["pair",1]}},
            "k":{"class_type":"KSampler","inputs":{"negative":["r",0],"positive":["pair",0]}}
        }))?;
        doc.payload("x", "y")?;
        doc.prompt.as_mut().unwrap()["r"]["inputs"]["in"] = json!(["pair", 0]);
        assert!(doc.payload("x", "y").is_err());
        Ok(())
    }
}
