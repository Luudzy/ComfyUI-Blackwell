//! A reversible scalar edit is bound to the same socket in both JSON documents.
use crate::{
    convert::widgets,
    workflow::{Document, Result, id},
};
use eframe::egui;
use serde_json::{Value, json};

#[derive(Clone)]
pub struct Change {
    node: String,
    name: String,
    slot: Option<(usize, usize)>,
    old: Value,
    new: Value,
}

fn options(spec: &Value) -> Option<&Vec<Value>> {
    spec[0].as_array().or_else(|| {
        (spec[0] == "COMBO")
            .then(|| spec[1]["options"].as_array())
            .flatten()
    })
}

fn integer(v: &Value) -> Option<i128> {
    v.as_i64()
        .map(i128::from)
        .or_else(|| v.as_u64().map(i128::from))
}

fn accepts(spec: &Value, v: &Value) -> bool {
    if !(v.is_string() || v.is_boolean() || v.is_number()) || spec[1]["forceInput"] == true {
        return false;
    }
    if let Some(choices) = options(spec) {
        return choices.contains(v);
    }
    let bounds = &spec[1];
    match spec[0].as_str() {
        Some("STRING") => v.is_string(),
        Some("BOOLEAN") => v.is_boolean(),
        Some("INT") => integer(v).is_some_and(|n| {
            integer(&bounds["min"]).is_none_or(|x| n >= x)
                && integer(&bounds["max"]).is_none_or(|x| n <= x)
        }),
        Some("FLOAT") => v.as_f64().is_some_and(|n| {
            bounds["min"].as_f64().is_none_or(|x| n >= x)
                && bounds["max"].as_f64().is_none_or(|x| n <= x)
        }),
        _ => false,
    }
}

pub struct Field<'a> {
    spec: &'a Value,
    current: &'a Value,
    key: &'a str,
    name: &'a str,
    slot: Option<(usize, usize)>,
}

impl<'a> Field<'a> {
    pub fn bind(
        doc: &'a Document,
        catalog: &'a Value,
        key: &'a str,
        name: &'a str,
        index: usize,
    ) -> Option<Self> {
        let api = doc.prompt.as_ref()?.get(key)?;
        let kind = api["class_type"].as_str()?;
        let current = api["inputs"].get(name)?;
        if !current.is_string() && !current.is_boolean() && !current.is_number() {
            return None;
        }
        let mut schema = &catalog[kind]["input"];
        let mut param = name;
        if kind == "SaveImageAdvanced" {
            if name == "format" || api["inputs"]["format"] != "png" {
                return None;
            }
            if let Some(sub) = name.strip_prefix("format.") {
                param = sub;
                schema = &schema["required"]["format"][1]["options"]
                    .as_array()?
                    .iter()
                    .find(|o| o["key"] == "png")?["inputs"];
            }
        }
        let spec = schema["required"]
            .get(param)
            .or_else(|| schema["optional"].get(param));
        let slot = if let Some(w) = &doc.workflow {
            let n = &w["nodes"][index];
            if id(&n["id"]).ok()? != key
                || n["type"] != kind
                || n.get("mode").is_some_and(|m| m != 0)
                || n["inputs"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|i| i["name"] == name && !i["link"].is_null())
            {
                return None;
            }
            let values = n["widgets_values"].as_array()?;
            let names = widgets(kind, values.len())?;
            let j = names.iter().position(|s| *s == name)?;
            if values.len() != names.len()
                || values[j] != *current
                || names
                    .iter()
                    .zip(values)
                    .any(|(s, v)| (*s == "@after" && v != "fixed") || (*s == "wildcard" && v != ""))
                || name == "wildcard"
                || !accepts(spec?, current)
            {
                return None;
            }
            Some((index, j))
        } else {
            None
        };
        let spec = spec.unwrap_or(&Value::Null);
        if !spec.is_null() && !accepts(spec, current) {
            return None;
        }
        Some(Self {
            spec,
            current,
            key,
            name,
            slot,
        })
    }
    pub fn change(&self, new: Value) -> Result<Change> {
        if self.slot.is_some()
            && self.name == "text"
            && new
                .as_str()
                .is_some_and(|s| s.contains(['{', '}']) || s.contains("/*") || s.contains("//"))
        {
            return Err("Dynamic prompts require the original frontend".into());
        }
        let ok = if self.spec.is_null() {
            (self.current.is_string() && new.is_string())
                || (self.current.is_boolean() && new.is_boolean())
                || (self.current.is_number()
                    && new.is_number()
                    && (integer(self.current).is_none() || integer(&new).is_some()))
        } else {
            accepts(self.spec, &new)
        };
        if !ok {
            return Err(format!("Invalid value for {}.{}", self.key, self.name).into());
        }
        Ok(Change {
            node: self.key.into(),
            name: self.name.into(),
            slot: self.slot,
            old: self.current.clone(),
            new,
        })
    }
    pub fn show(&self, ui: &mut egui::Ui) -> Result<Option<Change>> {
        let value = self.current;
        let mut next = value.clone();
        ui.weak(self.name);
        if let Some(opts) = options(self.spec) {
            let label = |v: &Value| {
                v.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string())
            };
            egui::ComboBox::from_id_salt((self.key, self.name))
                .width(ui.available_width())
                .selected_text(label(value))
                .show_ui(ui, |ui| {
                    for v in opts {
                        ui.selectable_value(&mut next, v.clone(), label(v));
                    }
                });
        } else if let Value::String(s) = &mut next {
            ui.add(
                egui::TextEdit::multiline(s)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY),
            );
        } else if let Value::Bool(b) = &mut next {
            ui.checkbox(b, "Enabled");
        } else if self.name == "seed" || integer(value).is_some_and(|n| n.abs() >= (1i128 << 53)) {
            // Never pass 64-bit seeds through DragValue's intermediate double.
            let mut s = value.to_string();
            if ui.text_edit_singleline(&mut s).changed() {
                next = serde_json::from_str(&s).map_err(|_| "Enter an integer seed")?;
            }
        } else if self.spec[0] == "FLOAT" || integer(value).is_none() {
            let mut n = value.as_f64().unwrap();
            let speed = self.spec[1]["step"].as_f64().unwrap_or(0.01);
            if ui.add(egui::DragValue::new(&mut n).speed(speed)).changed() {
                next = json!(n)
            }
        } else if let Some(mut n) = value.as_i64()
            && ui.add(egui::DragValue::new(&mut n)).changed()
        {
            next = json!(n)
        }
        if &next == value {
            Ok(None)
        } else {
            self.change(next).map(Some)
        }
    }
}

impl Change {
    pub fn apply(&self, doc: &mut Document, forward: bool) {
        let v = if forward { &self.new } else { &self.old };
        doc.prompt.as_mut().unwrap()[&self.node]["inputs"][&self.name] = v.clone();
        if let Some((i, j)) = self.slot {
            doc.workflow.as_mut().unwrap()["nodes"][i]["widgets_values"][j] = v.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Document, Value) {
        (
            Document {
                workflow: Some(
                    json!({"nodes":[{"id":"other","type":"Reroute"},{"id":"07","type":"KSampler",
                "widgets_values":[47,"fixed",20,4.5,"euler","normal",1.0],"extra":{"opaque":1}}],"links":[]}),
                ),
                prompt: Some(
                    json!({"07":{"class_type":"KSampler","inputs":{"steps":20,"seed":47,"cfg":4.5,"sampler_name":"euler"}}}),
                ),
            },
            json!({"KSampler":{"input":{"required":{"steps":["INT",{"min":1,"max":10000}],
            "seed":["INT",{"min":0,"max":u64::MAX}],"cfg":["FLOAT",{"min":0.0,"max":100.0}],
            "sampler_name":[["euler","euler_ancestral"]]}}}}),
        )
    }
    #[test]
    fn exact_undo_and_redo_in_both_documents() {
        let (mut d, c) = fixture();
        let before = d.payload("c", "p").unwrap();
        for (k, j, new) in [
            ("seed", 0, json!(u64::MAX)),
            ("steps", 2, json!(30)),
            ("cfg", 3, json!(3.25)),
            ("sampler_name", 4, json!("euler_ancestral")),
        ] {
            let change = Field::bind(&d, &c, "07", k, 1)
                .unwrap()
                .change(new.clone())
                .unwrap();
            for _ in 0..2 {
                change.apply(&mut d, true);
                let result = d.payload("c", "p").unwrap();
                assert_eq!(result["prompt"]["07"]["inputs"][k], new);
                assert_eq!(
                    result["extra_data"]["extra_pnginfo"]["workflow"]["nodes"][1]["widgets_values"]
                        [j],
                    new
                );
                change.apply(&mut d, false);
                assert_eq!(d.payload("c", "p").unwrap(), before);
            }
        }
    }
    #[test]
    fn refuses_ambiguous_bindings_and_bad_values() {
        let (mut d, c) = fixture();
        for bad in [
            json!(-1),
            json!(1.25),
            json!(10001),
            json!("30"),
            json!(["x", 0]),
        ] {
            assert!(
                Field::bind(&d, &c, "07", "steps", 1)
                    .unwrap()
                    .change(bad)
                    .is_err()
            );
        }
        assert!(Field::bind(&d, &c, "07", "steps", 0).is_none());
        assert!(
            Field::bind(&d, &c, "07", "sampler_name", 1)
                .unwrap()
                .change(json!("foo"))
                .is_err()
        );
        for (field, value) in [
            ("mode", json!(2)),
            ("type", json!("Other")),
            ("inputs", json!([{"name":"steps","link":0}])),
        ] {
            d.workflow.as_mut().unwrap()["nodes"][1][field] = value;
            assert!(Field::bind(&d, &c, "07", "steps", 1).is_none());
            d.workflow.as_mut().unwrap()["nodes"][1]
                .as_object_mut()
                .unwrap()
                .remove(field);
        }
        for (i, v) in [(1, json!("randomize")), (2, json!(5))] {
            let (mut d, c) = fixture();
            d.workflow.as_mut().unwrap()["nodes"][1]["widgets_values"][i] = v;
            assert!(Field::bind(&d, &c, "07", "steps", 1).is_none());
        }
    }
    #[test]
    fn dynamic_options_and_text() {
        assert!(accepts(
            &json!(["COMBO",{"options":["safe"]}]),
            &json!("safe")
        ));
        assert!(!accepts(
            &json!(["COMBO",{"options":["safe"]}]),
            &json!("other")
        ));
        let c = json!({"CLIPTextEncode":{"input":{"required":{"text":["STRING",{}]}}}});
        let mut d=Document::from_json(json!({"nodes":[{"id":4,"type":"CLIPTextEncode","widgets_values":["clouds"]}],"links":[]})).unwrap();
        d.compile(&c).unwrap();
        let field = Field::bind(&d, &c, "4", "text", 0).unwrap();
        for v in ["{sky|clouds}", "// note", "/* hidden */"] {
            assert!(field.change(json!(v)).is_err())
        }
        field.change(json!("rain")).unwrap().apply(&mut d, true);
        assert_eq!(
            crate::convert::prompt(d.workflow.as_ref().unwrap(), &c).unwrap(),
            *d.prompt.as_ref().unwrap()
        );
    }
}
