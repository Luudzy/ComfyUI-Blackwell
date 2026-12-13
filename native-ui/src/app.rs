use crate::{
    client::{self, Channel, Command, Event},
    workflow::{Document, Graph, Result},
};
use eframe::egui::{
    self, Align2, Color32 as C, FontId, Pos2, Rect, RichText, Stroke, Vec2, pos2, vec2,
};
use serde_json::{Value, json};
use std::{
    collections::{HashSet, VecDeque},
    time::Instant,
};

const BLUE: C = C::from_rgb(78, 154, 255);
const BG: C = C::from_rgb(22, 23, 26);
const MUTED: C = C::from_rgb(154, 160, 171);
const PANEL: C = C::from_rgb(32, 34, 38);
const W: f32 = 214.;
const H: f32 = 116.;

fn tint(kind: &str) -> C {
    match kind {
        "KSampler" | "KSamplerAdvanced" => C::from_rgb(113, 170, 248),
        "FaceDetailer" | "EyeDetailer" => C::from_rgb(101, 207, 181),
        "CLIPTextEncode" => C::from_rgb(247, 187, 97),
        "SaveImage" | "SaveImageAdvanced" | "ImageUpscaleWithModel" => C::from_rgb(136, 183, 212),
        "LoraLoader" | "CheckpointLoaderSimple" | "AnimaBoosterLoader" => {
            C::from_rgb(184, 142, 233)
        }
        _ => C::from_rgb(148, 155, 168),
    }
}
fn default_focus(graph: &Graph) -> HashSet<usize> {
    graph
        .nodes
        .iter()
        .position(|n| n.kind == "KSampler")
        .into_iter()
        .collect()
}
pub fn example() -> Result<Document> {
    Document::from_json(json!({
        "canvas":{"class_type":"EmptyImage","inputs":{"width":512,"height":512,"batch_size":1,"color":1661563}},
        "save":{"class_type":"SaveImage","inputs":{"images":["canvas",0],"filename_prefix":"BlackwellNative"}}
    }))
}
pub fn synthetic(n: usize) -> Result<Document> {
    if ![10, 50, 100, 500, 1000].contains(&n) {
        return Err("Supported sizes: 10, 50, 100, 500, 1000".into());
    }
    let mut v = json!({"nodes":[],"links":[]});
    for i in 0..n {
        v["nodes"].as_array_mut().unwrap().push(
            json!({"id":i,"type":"TestNode","pos":[i%20*250,i/20*164],"inputs":[{"name":"image"}]}),
        );
        if i > 0 {
            v["links"]
                .as_array_mut()
                .unwrap()
                .push(json!([i, i - 1, 0, i, 0, "IMAGE"]))
        }
    }
    Document::from_json(v)
}

#[derive(Clone)]
enum Edit {
    Move(usize, [f32; 2], [f32; 2]),
    Link(String, String, Value, Value),
    Widget(crate::widget::Change),
    Schedule(crate::sampling::Steps, [u64; 3]),
}
pub struct App {
    doc: Document,
    graph: Graph,
    net: Channel,
    engine: crate::engine::Engine,
    base_result: Option<tokio::sync::oneshot::Receiver<Result<egui::ColorImage>>>,
    port: u16,
    online: bool,
    active: Option<String>,
    pending: usize,
    catalog: Value,
    names: Vec<String>,
    history: Vec<(String, String, Option<Value>)>,
    log: VecDeque<String>,
    search: String,
    selected: HashSet<usize>,
    origin: Vec2,
    zoom: f32,
    fit: bool,
    drag: Vec<(usize, [f32; 2])>,
    undo: Vec<Vec<Edit>>,
    redo: Vec<Vec<Edit>>,
    texture: Option<egui::TextureHandle>,
    is_preview: bool,
    previews: bool,
    smoke: bool,
    bench: bool,
    first: Instant,
    last: Instant,
    frames: Vec<f64>,
    paint: Vec<f64>,
    visible: usize,
    min_visible: usize,
    started: bool,
    expanded: Option<String>,
    error: Option<String>,
}
impl App {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        doc: Document,
        port: u16,
        smoke: bool,
        bench: bool,
        engine: crate::engine::Engine,
    ) -> Result<Self> {
        let mut style = (*cc.egui_ctx.style()).clone();
        style.visuals = egui::Visuals::dark();
        style.visuals.panel_fill = PANEL;
        style.visuals.window_fill = PANEL;
        style.visuals.extreme_bg_color = BG;
        style.visuals.selection.bg_fill = C::from_rgb(37, 91, 163);
        style.spacing.button_padding = vec2(10., 6.);
        style.spacing.item_spacing = vec2(7., 7.);
        cc.egui_ctx.set_style(style);
        let graph = doc.graph()?;
        let net = client::start(port, Some(cc.egui_ctx.clone()))?;
        let selected = default_focus(&graph);
        Ok(Self {
            doc,
            graph,
            net,
            engine,
            base_result: None,
            port,
            online: false,
            active: None,
            pending: 0,
            catalog: Value::Null,
            names: vec![],
            history: vec![],
            log: VecDeque::new(),
            search: String::new(),
            selected,
            origin: Vec2::ZERO,
            zoom: 1.,
            fit: true,
            drag: vec![],
            undo: vec![],
            redo: vec![],
            texture: None,
            is_preview: false,
            previews: true,
            smoke,
            bench,
            first: Instant::now(),
            last: Instant::now(),
            frames: vec![],
            paint: vec![],
            visible: 0,
            min_visible: usize::MAX,
            started: false,
            expanded: None,
            error: None,
        })
    }
    fn notify(&mut self, s: impl Into<String>) {
        if self.log.len() == 16 {
            self.log.pop_back();
        }
        self.log.push_front(s.into());
    }
    fn send(&mut self, c: Command) {
        if self.net.commands.try_send(c).is_err() {
            self.error = Some("Client busy. Please retry.".into())
        }
    }
    fn load(&mut self, path: &std::path::Path) {
        match Document::load(path).and_then(|d| Ok((d.graph()?, d))) {
            Ok((g, d)) => {
                self.graph = g;
                self.doc = d;
                self.selected = default_focus(&self.graph);
                self.undo.clear();
                self.redo.clear();
                self.drag.clear();
                self.fit = true;
                self.error = None;
                self.notify("Opened workflow");
                if self.online
                    && let Err(e) = self.doc.compile(&self.catalog)
                {
                    self.notify(e.to_string())
                }
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }
    fn save(&mut self, api: bool) {
        if let Some(p) = rfd::FileDialog::new()
            .add_filter("JSON", &["json"])
            .set_file_name(if api {
                "prompt-copy.json"
            } else {
                "workflow-copy.json"
            })
            .save_file()
        {
            match self.doc.export(&p, api) {
                Ok(_) => self.notify("Saved a new copy"),
                Err(e) => self.error = Some(e.to_string()),
            }
        }
    }
    fn run(&mut self) {
        if self.base_result.is_some() || self.active.is_some() || !self.online {
            return;
        }
        let id = uuid::Uuid::new_v4().to_string();
        match self.doc.payload(&self.net.id, &id) {
            Ok(payload) => {
                if self.net.commands.try_send(Command::Queue(payload)).is_ok() {
                    self.active = Some(id);
                    self.texture = None;
                    self.error = None;
                } else {
                    self.error = Some("Client busy".into())
                }
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }
    fn put_image(&mut self, ctx: &egui::Context, img: impl Into<egui::ImageData>, preview: bool) {
        if let Some(handle) = &mut self.texture {
            handle.set(img, egui::TextureOptions::LINEAR)
        } else {
            self.texture = Some(ctx.load_texture("result", img, egui::TextureOptions::LINEAR))
        }
        self.is_preview = preview;
    }
    fn events(&mut self, ctx: &egui::Context, minimized: bool) {
        while let Ok(e) = self.net.events.try_recv() {
            match e {
                Event::Online(b) => {
                    self.online = b;
                    if b {
                        self.notify("Backend connected")
                    }
                }
                Event::Catalog(c) => {
                    self.names = c
                        .as_object()
                        .into_iter()
                        .flat_map(|v| v.keys().cloned())
                        .collect();
                    self.names.sort();
                    self.catalog = c;
                    if !self.bench
                        && let Err(e) = self.doc.compile(&self.catalog)
                    {
                        self.notify(e.to_string())
                    }
                }
                Event::History(items) => self.history = items,
                Event::Pending(n) => self.pending = n,
                Event::Submitted(id) => {
                    self.notify(format!("Queued {}", &id[..8]));
                    self.active = Some(id);
                }
                Event::Done(_, ok) => {
                    self.active = None;
                    if self.is_preview {
                        self.texture = None
                    }
                    self.notify(if ok { "Completed" } else { "Stopped or failed" })
                }
                Event::Image(img) => self.put_image(ctx, img, false),
                Event::Notice(s) => self.notify(s),
                Event::Error(s) => {
                    self.notify(&s);
                    self.error = Some(s);
                }
            }
        }
        if self.net.preview.has_changed().unwrap_or(false) {
            let preview = self.net.preview.borrow_and_update().clone();
            if self.previews
                && !minimized
                && let Some((id, img)) = preview
                && self.active.as_ref() == Some(&id)
            {
                self.put_image(ctx, img, true);
            }
        }
    }
    fn edit(&mut self, edits: &[Edit], forward: bool) {
        for edit in edits {
            match edit {
                Edit::Move(i, a, b) => {
                    let pos = if forward { *b } else { *a };
                    self.graph.nodes[*i].pos = pos;
                    self.doc.move_node(*i, pos)
                }
                Edit::Schedule(steps, values) => {
                    steps.apply(&mut self.doc, if forward { *values } else { steps.before })
                }
                Edit::Widget(change) => change.apply(&mut self.doc, forward),
                Edit::Link(id, k, a, b) => {
                    self.doc.prompt.as_mut().unwrap()[id]["inputs"][k] =
                        if forward { b } else { a }.clone();
                    if a.is_array() || b.is_array() {
                        // Only links changed. Preserve the user's API canvas positions.
                        if let Ok(projected) = self.doc.graph() {
                            self.graph.edges = projected.edges;
                        }
                    }
                }
            }
        }
    }
    fn record(&mut self, edits: Vec<Edit>) {
        if edits.is_empty() {
            return;
        }
        self.edit(&edits, true);
        if self.undo.len() == 64 {
            self.undo.remove(0);
        }
        self.undo.push(edits);
        self.redo.clear()
    }
    fn travel(&mut self, forward: bool) {
        if let Some(op) = if forward {
            self.redo.pop()
        } else {
            self.undo.pop()
        } {
            self.edit(&op, forward);
            if forward {
                self.undo.push(op)
            } else {
                self.redo.push(op)
            }
        }
    }
    fn native_panel(&mut self, ui: &mut egui::Ui) {
        let crate::engine::Engine::NativeBase(port) = self.engine else {
            return;
        };
        ui.strong("sd.cpp · Experimental");
        ui.weak(format!(
            "Local port {port} · 832 × 1216 only. Run uses ComfyUI for the full graph."
        ));
        if self.base_result.is_some() {
            ui.spinner();
            ui.label("Rendering base image…");
        } else if ui
            .add_enabled(
                self.active.is_none() && self.pending == 0 && self.doc.prompt.is_some(),
                egui::Button::new("Save base image only…"),
            )
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("PNG", &["png"])
                .set_file_name("anima-base.png")
                .save_file()
        {
            match self.engine.base_job(&self.doc, path) {
                Err(e) => self.error = Some(e.to_string()),
                Ok(job) => {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    let ctx = ui.ctx().clone();
                    self.base_result = Some(rx);
                    self.error = None;
                    tokio::spawn(async move {
                        let _ = tx.send(job.execute().await);
                        ctx.request_repaint();
                    });
                }
            }
        }
        ui.separator();
    }
    fn header(&mut self, ctx: &egui::Context) {
        let keys = !ctx.wants_keyboard_input();
        let shortcut = |key| keys && ctx.input(|i| i.modifiers.command && i.key_pressed(key));
        egui::TopBottomPanel::top("toolbar").show(ctx,|ui|{
            ui.add_space(5.);
            ui.horizontal(|ui|{
                let (logo,_)=ui.allocate_exact_size(vec2(21.,22.),egui::Sense::hover());
                for i in 0..3{
                    let p=logo.min+vec2(2.,(i*7+2) as f32);
                    ui.painter().line_segment([p,p+vec2(if i==1{12.}else{17.},0.)],Stroke::new(3.0_f32,BLUE));
                }
                ui.label(RichText::new("BLACKWELL").strong().size(15.));
                ui.label(RichText::new("NATIVE").small().color(BLUE));ui.separator();
                if (ui.button("Open").clicked()||shortcut(egui::Key::O)) && let Some(p)=rfd::FileDialog::new().add_filter("Workflow",&["json","png"]).pick_file(){self.load(&p)}
                if self.doc.workflow.is_some()&&ui.button("Save copy").clicked(){self.save(false)}
                if self.doc.prompt.is_some()&&ui.button("Export API").clicked(){self.save(true)}
                if shortcut(egui::Key::S){self.save(self.doc.workflow.is_none())}
                if ui.add_enabled(!self.undo.is_empty(),egui::Button::new("Undo")).clicked()||shortcut(egui::Key::Z){self.travel(false)}
                if ui.add_enabled(!self.redo.is_empty(),egui::Button::new("Redo")).clicked()||shortcut(egui::Key::Y){self.travel(true)}
                ui.hyperlink_to("Original UI ↗",format!("http://127.0.0.1:{}/",self.port));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center),|ui|{
                    if self.active.is_some(){
                        if ui.button("Cancel job").clicked(){self.send(Command::Cancel)}
                    }else if ui.add_enabled(self.base_result.is_none()&&self.online&&self.doc.prompt.is_some(),egui::Button::new(RichText::new("▶  Run").color(C::WHITE).strong()).fill(C::from_rgb(29,101,210)).min_size(vec2(104.,30.))).clicked()||shortcut(egui::Key::Enter){self.run()}
                    ui.label(format!("Queue  {}",self.pending));
                    ui.colored_label(if self.online{C::LIGHT_GREEN}else{MUTED},if self.online{"●  Local"}else{"○  Offline"});
                });
            });
            ui.add_space(5.);
            if self.doc.prompt.is_none()&&!self.bench{ui.label("Layout only. Open the original UI to run this workflow, or import its API JSON.");}
            if let Some(s)=self.error.clone(){ui.horizontal(|ui|{if ui.button("×").clicked(){self.error=None}ui.colored_label(C::LIGHT_RED,s);});}
        });
    }
    fn library(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("library")
            .default_width(228.)
            .width_range(174.0..=360.)
            .show(ctx, |ui| {
                ui.add_space(8.);
                ui.horizontal(|ui| {
                    ui.strong("Workflow");
                    ui.weak(format!("{} nodes", self.graph.nodes.len()));
                });
                egui::ScrollArea::vertical()
                    .id_salt("workflow-navigation")
                    .max_height(if self.online {
                        ui.available_height() * 0.36
                    } else {
                        ui.available_height() * 0.72
                    })
                    .show_rows(ui, 20., self.graph.nodes.len(), |ui, rows| {
                        for i in rows {
                            let node = &self.graph.nodes[i];
                            ui.horizontal(|ui| {
                                let (dot, _) =
                                    ui.allocate_exact_size(vec2(10., 16.), egui::Sense::hover());
                                ui.painter()
                                    .circle_filled(dot.center(), 3., tint(&node.kind));
                                let label = format!("{}   #{}", node.kind, node.id);
                                if ui
                                    .add(
                                        egui::Button::new(label)
                                            .selected(self.selected.contains(&i))
                                            .frame(self.selected.contains(&i))
                                            .truncate(),
                                    )
                                    .clicked()
                                {
                                    self.selected.clear();
                                    self.selected.insert(i);
                                }
                            });
                        }
                    });
                ui.separator();
                ui.horizontal(|ui| {
                    ui.strong("Node library");
                    ui.weak(self.names.len().to_string());
                });
                ui.add(
                    egui::TextEdit::singleline(&mut self.search)
                        .hint_text("Search nodes")
                        .desired_width(f32::INFINITY),
                );
                if let Some(name) = self.expanded.clone() {
                    ui.horizontal(|ui| {
                        if ui.small_button("×").clicked() {
                            self.expanded = None
                        }
                        ui.strong(&name);
                    });
                    ui.label(self.catalog[&name]["category"].as_str().unwrap_or(""));
                    egui::ScrollArea::vertical()
                        .id_salt("schema")
                        .max_height(130.)
                        .show(ui, |ui| {
                            for group in ["required", "optional"] {
                                for (k, v) in self.catalog[&name]["input"][group]
                                    .as_object()
                                    .into_iter()
                                    .flatten()
                                {
                                    ui.label(format!(
                                        "{} · {}",
                                        k,
                                        v.get(0).and_then(Value::as_str).unwrap_or("combo")
                                    ));
                                }
                            }
                        });
                    ui.separator();
                }
                if !self.online {
                    ui.label(
                        RichText::new("Connect to load the node catalog.")
                            .size(12.)
                            .color(MUTED),
                    );
                }
                let term = self.search.to_lowercase();
                let names: Vec<_> = self
                    .names
                    .iter()
                    .filter(|n| term.is_empty() || n.to_lowercase().contains(&term))
                    .collect();
                egui::ScrollArea::vertical().id_salt("catalog").show_rows(
                    ui,
                    19.,
                    names.len(),
                    |ui, rows| {
                        for i in rows {
                            let n = names[i];
                            if ui
                                .add(egui::Button::new(n.as_str()).frame(false).truncate())
                                .on_hover_text(n)
                                .clicked()
                            {
                                self.expanded = Some(n.clone())
                            }
                        }
                    },
                );
            });
    }
    fn inspector(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("results")
            .default_width(275.)
            .width_range(216.0..=460.)
            .show(ctx, |ui| {
                ui.add_space(8.);
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong(if self.is_preview && self.texture.is_some() {
                            "Preview"
                        } else {
                            "Output"
                        });
                        if ui.small_button("Release").clicked() {
                            self.texture = None;
                        }
                        if ui.checkbox(&mut self.previews, "Live").changed()
                            && !self.previews
                            && self.is_preview
                        {
                            self.texture = None
                        }
                    });
                    if let Some(t) = &self.texture {
                        let size = t.size_vec2();
                        ui.image((
                            t.id(),
                            size * (ui.available_width() / size.x).min(302. / size.y),
                        ));
                    } else {
                        let (r, _) = ui.allocate_exact_size(
                            vec2(ui.available_width(), 110.),
                            egui::Sense::hover(),
                        );
                        ui.painter().rect_filled(r, 6., BG);
                        ui.painter().text(
                            r.center(),
                            Align2::CENTER_CENTER,
                            "Waiting for an image",
                            FontId::proportional(13.),
                            MUTED,
                        );
                    }
                    if self.active.is_some() {
                        let (node, i, n) = self.net.progress.borrow().clone();
                        ui.add(
                            egui::ProgressBar::new(i as f32 / n.max(1) as f32)
                                .text(format!("Node {node}    {i}/{n}")),
                        );
                    }
                    ui.separator();
                    if self.active.is_none()
                        && let Some(steps) = crate::sampling::Steps::detect(&self.doc)
                    {
                        let [k, f, e] = steps.before;
                        ui.strong(format!("Steps   {k} / {f} / {e}"));
                        ui.weak("KSampler · Face · Eyes");
                        ui.horizontal_wrapped(|ui| {
                            for (name, values) in [
                                ("Reference 30/24/16", crate::sampling::QUALITY),
                                ("Daily E3 20/16/10", crate::sampling::DAILY),
                            ] {
                                if ui
                                    .add_enabled(steps.before != values, egui::Button::new(name))
                                    .clicked()
                                {
                                    self.record(vec![Edit::Schedule(steps.clone(), values)]);
                                }
                            }
                        });
                        ui.weak("Changes steps only. Daily can change image details.");
                        ui.separator();
                    }
                    self.native_panel(ui);
                    ui.strong("Inspector");
                    let mut changes = vec![];
                    if let Some(&i) = self.selected.iter().min() {
                        let node = &self.graph.nodes[i];
                        ui.label(format!("{}  #{}", node.kind, node.id));
                        for role in ["positive", "negative"] {
                            match self.graph.encoders(i, role) {
                                Ok(ids) if !ids.is_empty() => {
                                    ui.label(format!("{role} ← {}", ids.join(", ")));
                                }
                                Err(e) => {
                                    ui.colored_label(C::LIGHT_RED, e.to_string());
                                }
                                _ => {}
                            }
                        }
                        if let Some(prompt) = &self.doc.prompt {
                            for (k, v) in
                                prompt[&node.id]["inputs"].as_object().into_iter().flatten()
                            {
                                if self.doc.workflow.is_none()
                                    && let Some([source, port]) = v.as_array().map(Vec::as_slice)
                                    && port.is_u64()
                                    && self.graph.edges.iter().any(|e| e.to == i && &e.slot == k)
                                {
                                    let mut next = v.clone();
                                    ui.weak(k);
                                    let from = crate::workflow::id(source).unwrap_or_default();
                                    egui::ComboBox::from_id_salt(("link", &node.id, k))
                                        .width(ui.available_width())
                                        .selected_text(format!("#{}   ·   output {}", from, port))
                                        .show_ui(ui, |ui| {
                                            let choices =
                                                self.graph.compatible(&self.catalog, i, k);
                                            if choices.is_empty() {
                                                ui.weak("No compatible sources");
                                            }
                                            for (j, output) in choices {
                                                let n = &self.graph.nodes[j];
                                                let label = format!(
                                                    "{}   #{}   ·   {}",
                                                    n.kind, n.id, output
                                                );
                                                ui.selectable_value(
                                                    &mut next,
                                                    json!([n.id, output]),
                                                    label,
                                                );
                                            }
                                        });
                                    if next != *v {
                                        changes.push(Edit::Link(
                                            node.id.clone(),
                                            k.clone(),
                                            v.clone(),
                                            next,
                                        ))
                                    }
                                    continue;
                                }
                                if let Some(field) = crate::widget::Field::bind(
                                    &self.doc,
                                    &self.catalog,
                                    &node.id,
                                    k,
                                    i,
                                ) {
                                    match ui.push_id((&node.id, k), |ui| field.show(ui)).inner {
                                        Ok(Some(change)) => changes.push(Edit::Widget(change)),
                                        Err(e) => self.error = Some(e.to_string()),
                                        _ => {}
                                    }
                                } else if v.is_boolean() || v.is_number() || v.is_string() {
                                    ui.weak(format!("{k} · original UI"));
                                }
                            }
                        }
                    } else {
                        ui.weak("Select a node on the canvas.");
                    }
                    self.record(changes);
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.strong("History");
                        if ui.small_button("Refresh").clicked() {
                            self.send(Command::Refresh)
                        }
                    });
                    let mut show = None;
                    for (id, status, file) in &self.history {
                        if ui
                            .add_enabled(
                                file.is_some() && self.active.is_none(),
                                egui::Button::new(format!(
                                    "{}   ·   {}",
                                    id.chars().take(8).collect::<String>(),
                                    status
                                )),
                            )
                            .clicked()
                        {
                            show = file.clone()
                        }
                    }
                    if let Some(f) = show {
                        self.send(Command::View(f))
                    }
                    ui.separator();
                    ui.strong("Activity");
                    for s in &self.log {
                        ui.weak(s);
                    }
                });
            });
    }
    fn canvas(&mut self, ui: &mut egui::Ui) {
        let (area, response) =
            ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());
        let p = ui.painter_at(area);
        p.rect_filled(area, 0., BG);
        if self.fit && !self.graph.nodes.is_empty() {
            let mut bounds = Rect::NOTHING;
            for node in &self.graph.nodes {
                bounds.extend_with(pos2(node.pos[0], node.pos[1]));
            }
            bounds.max += vec2(W, H);
            self.zoom = ((area.width() - 80.) / bounds.width())
                .min((area.height() - 80.) / bounds.height())
                .clamp(0.08, 1.);
            self.origin = area.size() / 2. - bounds.center().to_vec2() * self.zoom;
            self.fit = false;
        }
        let pointer = ui.input(|i| i.pointer.hover_pos());
        if let Some(cursor) = pointer.filter(|pos| area.contains(*pos)) {
            let scale = ui.input(|i| i.zoom_delta() * (i.smooth_scroll_delta.y * 0.002).exp());
            let z = (self.zoom * scale).clamp(0.06, 2.5);
            let offset = cursor - area.min;
            self.origin = offset - (offset - self.origin) * (z / self.zoom);
            self.zoom = z;
        }
        let z = self.zoom;
        let grid = if z < 0.5 { 128. * z } else { 32. * z };
        let base = area.min + self.origin;
        let mut x = area.left() + self.origin.x.rem_euclid(grid);
        while x < area.right() {
            p.vline(x, area.y_range(), Stroke::new(0.6_f32, C::from_gray(42)));
            x += grid;
        }
        let mut y = area.top() + self.origin.y.rem_euclid(grid);
        while y < area.bottom() {
            p.hline(area.x_range(), y, Stroke::new(0.6_f32, C::from_gray(42)));
            y += grid;
        }
        let rect =
            |pos: [f32; 2]| Rect::from_min_size(base + vec2(pos[0], pos[1]) * z, vec2(W, H) * z);
        let hit = |point: Pos2| {
            self.graph
                .nodes
                .iter()
                .rposition(|n| rect(n.pos).contains(point))
        };
        if response.clicked() || response.drag_started() {
            let start = if response.drag_started() {
                ui.input(|i| i.pointer.press_origin())
            } else {
                response.interact_pointer_pos()
            };
            let target = start.and_then(hit);
            let shift = ui.input(|i| i.modifiers.shift || i.modifiers.command);
            if !shift && !target.is_some_and(|i| self.selected.contains(&i)) {
                self.selected.clear()
            }
            if let Some(i) = target {
                if shift && response.clicked() && self.selected.contains(&i) {
                    self.selected.remove(&i);
                } else {
                    self.selected.insert(i);
                }
                if response.drag_started() {
                    self.drag = self
                        .selected
                        .iter()
                        .map(|i| (*i, self.graph.nodes[*i].pos))
                        .collect();
                }
            }
        }
        if response.dragged() {
            let d = response.drag_delta();
            if self.drag.is_empty() {
                self.origin += d
            } else {
                for &(i, _) in &self.drag {
                    let pos = &mut self.graph.nodes[i].pos;
                    pos[0] += d.x / z;
                    pos[1] += d.y / z;
                }
            }
        }
        if response.drag_stopped() {
            let ops = self
                .drag
                .drain(..)
                .map(|(i, a)| Edit::Move(i, a, self.graph.nodes[i].pos))
                .collect();
            self.record(ops)
        }
        for e in &self.graph.edges {
            let a = rect(self.graph.nodes[e.from].pos).right_center();
            let b = rect(self.graph.nodes[e.to].pos).left_center()
                + vec2(
                    0.,
                    match e.slot.as_str() {
                        "positive" => -14.,
                        "negative" => 14.,
                        _ => 0.,
                    },
                ) * z;
            let d = vec2(((b.x - a.x).abs() * 0.45).max(48. * z), 0.);
            if !Rect::from_two_pos(a, b).expand(d.x).intersects(area) {
                continue;
            }
            let c = match e.slot.as_str() {
                "positive" => C::from_rgb(255, 184, 87),
                "negative" => C::from_rgb(230, 119, 95),
                "model" => C::from_rgb(167, 133, 222),
                _ => C::from_rgb(116, 177, 199),
            };
            p.add(egui::epaint::CubicBezierShape::from_points_stroke(
                [a, a + d, b - d, b],
                false,
                C::TRANSPARENT,
                Stroke::new((2. * z).max(1.), c),
            ));
        }
        self.visible = 0;
        for (i, node) in self.graph.nodes.iter().enumerate() {
            let r = rect(node.pos);
            if !r.intersects(area) {
                continue;
            }
            self.visible += 1;
            if self.selected.contains(&i) {
                p.rect_filled(r.expand(2.), 7., BLUE);
            }
            p.rect_filled(r, 6., C::from_rgb(49, 51, 56));
            p.rect_filled(
                Rect::from_min_size(r.min, vec2(r.width(), 30. * z)),
                5.,
                C::from_rgb(68, 71, 79),
            );
            if z < 0.62 {
                p.rect_filled(
                    Rect::from_min_size(r.min, vec2(r.width(), 2.5)),
                    1.,
                    tint(&node.kind),
                );
                if z >= 0.21 {
                    let short = match node.kind.as_str() {
                        "AnimaBoosterLoader" => "Anima",
                        "CLIPTextEncode" => "CLIP text",
                        "UltralyticsDetectorProvider" => "Detector",
                        "LoraLoader" => "LoRA",
                        "EmptyLatentImage" | "EmptySD3LatentImage" => "Latent",
                        "SaveImage" | "SaveImageAdvanced" => "Save",
                        "ImageUpscaleWithModel" => "Upscale",
                        "UpscaleModelLoader" => "Upscaler",
                        "FaceDetailer" => "Detailer",
                        k => k,
                    };
                    let chars = ((r.width() - 6.) / 5.7).max(4.) as usize;
                    let label: String = short.chars().take(chars).collect();
                    p.text(
                        r.center() - vec2(0., 4.),
                        Align2::CENTER_CENTER,
                        label,
                        FontId::proportional(10.5),
                        C::WHITE,
                    );
                    if z >= 0.25 {
                        p.text(
                            r.center() + vec2(0., 7.5),
                            Align2::CENTER_CENTER,
                            format!("#{}", node.id.chars().take(chars).collect::<String>()),
                            FontId::monospace(9.),
                            MUTED,
                        );
                    }
                }
                continue;
            }
            let title = node.kind.chars().take(26).collect::<String>();
            p.text(
                r.min + vec2(12., 15.) * z,
                Align2::LEFT_CENTER,
                title,
                FontId::proportional(13. * z),
                C::WHITE,
            );
            p.text(
                r.min + vec2(14., 55.) * z,
                Align2::LEFT_CENTER,
                format!("#{}", node.id.chars().take(22).collect::<String>()),
                FontId::monospace(11. * z),
                MUTED,
            );
            if let Some(v) = self
                .doc
                .prompt
                .as_ref()
                .and_then(|v| v.get(&node.id))
                .and_then(|n| n["inputs"].as_object())
            {
                let hint = v
                    .iter()
                    .filter(|(_, v)| v.is_number())
                    .take(2)
                    .map(|(k, v)| format!("{k} {v}"))
                    .collect::<Vec<_>>()
                    .join("   ");
                p.text(
                    r.min + vec2(14., 87.) * z,
                    Align2::LEFT_CENTER,
                    hint.chars().take(28).collect::<String>(),
                    FontId::proportional(12. * z),
                    C::LIGHT_GRAY,
                );
            }
            p.circle_filled(r.left_center(), 4. * z, MUTED);
            p.circle_filled(r.right_center(), 4. * z, BLUE);
        }
    }
}
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        if !self.started {
            if std::env::var_os("BLACKWELL_IDLE_SAMPLE").is_some() {
                ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
            }
            self.started = true;
        }
        let minimized = ctx.input(|i| i.viewport().minimized.unwrap_or(false));
        self.net.set_previews(self.previews && !minimized);
        if minimized && self.is_preview {
            self.texture = None;
        }
        self.events(ctx, minimized);
        if let Some(rx) = self.base_result.as_mut() {
            match rx.try_recv() {
                Ok(result) => {
                    self.base_result = None;
                    match result {
                        Ok(img) => {
                            self.put_image(ctx, img, false);
                            self.notify("Base image saved · sd.cpp");
                        }
                        Err(e) => self.error = Some(e.to_string()),
                    }
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    self.base_result = None;
                    self.error = Some("Native request stopped".into());
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {}
            }
        }
        if let Some(f) = ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone())) {
            self.load(&f)
        }
        if !ctx.wants_keyboard_input() && ctx.input(|i| i.key_pressed(egui::Key::F)) {
            self.fit = true;
        }
        self.header(ctx);
        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("Fit graph").clicked() {
                    self.fit = true
                }
                ui.monospace(format!("{:.0}%", self.zoom * 100.));
                ui.weak(format!(
                    "{} nodes   ·   {} links   ·   {} selected",
                    self.graph.nodes.len(),
                    self.graph.edges.len(),
                    self.selected.len()
                ));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("127.0.0.1:{}    /    E3", self.port));
                });
            });
        });
        self.library(ctx);
        self.inspector(ctx);
        if self.bench {
            self.fit = false;
            self.zoom = 0.8;
            let t = self.frames.len() as f32 / 199.;
            let distance = t * (self.graph.nodes.len().min(20) as f32 * 200. - 600.);
            self.origin = vec2(24. - distance, 56.);
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| self.canvas(ui));
        if self.smoke
            && let Some(path) = std::env::var_os("BLACKWELL_RENDER_SNAPSHOT")
        {
            if self.frames.len() == 2 {
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            }
            ctx.input(|i| {
                for event in &i.events {
                    if let egui::Event::Screenshot { image, .. } = event
                        && let Ok(file) = std::fs::File::create_new(&path)
                    {
                        let mut encoder =
                            png::Encoder::new(file, image.width() as u32, image.height() as u32);
                        encoder.set_color(png::ColorType::Rgba);
                        let pixels: Vec<_> =
                            image.pixels.iter().flat_map(|p| p.to_array()).collect();
                        if let Ok(mut writer) = encoder.write_header() {
                            let _ = writer.write_image_data(&pixels);
                        }
                    }
                }
            });
        }
        if self.bench || self.smoke {
            self.min_visible = self.min_visible.min(self.visible);
            self.frames.push((now - self.last).as_secs_f64() * 1000.);
            self.last = now;
            self.paint.push(now.elapsed().as_secs_f64() * 1000.);
            if self.frames.len() == if self.bench { 200 } else { 8 } {
                println!(
                    "nodes={} min_visible={} elapsed_ms={} frame_ms={:?} update_ms={:?}",
                    self.graph.nodes.len(),
                    self.min_visible,
                    self.first.elapsed().as_millis(),
                    stats(&mut self.frames[4..]),
                    stats(&mut self.paint[4..])
                );
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                ctx.request_repaint()
            }
        }
    }
}
fn stats(values: &mut [f64]) -> [f64; 3] {
    values.sort_by(f64::total_cmp);
    [50, 95, 99].map(|q| (values[(values.len() - 1) * q / 100] * 1000.).round() / 1000.)
}
