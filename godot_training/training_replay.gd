extends Control

const BACK := Color("#0c111a")
const PANEL := Color("#121c29")
const BORDER := Color("#273748")
const FG := Color("#edf5fe")
const DIM := Color("#a5b7cb")
const CYAN := Color("#6fe3ee")
const STAGES := {
	"A_geometry_capability": "A  几何能力",
	"B_electric_topology": "B  电拓扑",
	"C_thermal_constraint": "C  热约束",
	"D_multi_physics": "D  多物理",
}
const KINDS := {
	"initial": "初始结构", "candidate": "仅筛查候选",
	"move": "选中的材料动作", "recheck": "100 V 耦合复评", "sac": "SAC 训练动作",
}

var catalog: Dictionary
var chunk_file: FileAccess
var scene_shapes: Node3D
var change_shapes: Node3D
var change_toggle: CheckButton
var camera: Camera3D
var plane: QuadMesh
var instances: Dictionary = {}
var cache: Dictionary = {}
var cached_order: Array[int] = []
var active_ids: Dictionary = {}
var run: Dictionary
var frames: Array
var frame_i := 0
var yaw := 0.88
var pitch := 0.42
var distance := 28.0
var elapsed := 0.0
var speed := 3.0
var playing := false
var loading_frame := false
var choosing_run := false
var replay_title: Label
var run_menu: OptionButton
var filter_button: CheckButton
var play_button: Button
var bar: HSlider
var frame_label: Label
var viewport_overlay: Label
var card_status: Label
var card_stage: Label
var card_coverage: Label
var values: Dictionary = {}
var actual_shape: String = ""


func _ready() -> void:
	setup_theme()
	build_interface()
	var file := FileAccess.open("res://data/catalog.json", FileAccess.READ)
	chunk_file = FileAccess.open("res://data/chunks.bin", FileAccess.READ)
	if file == null or chunk_file == null:
		viewport_overlay.text = "回放数据尚未导出"
		viewport_overlay.show()
		return
	var parsed: Variant = JSON.parse_string(file.get_as_text())
	if not parsed is Dictionary or parsed.get("schema") != 1:
		push_error("Invalid replay catalog")
		return
	catalog = parsed
	var first := 0
	for i in range(catalog.runs.size()):
		var item: Dictionary = catalog.runs[i]
		run_menu.add_item(run_name(item))
		if item.id == "topology_policy_pilot_hierarchical_rl_s1":
			first = i
	run_menu.select(first)
	select_run(first)
	if "--self-test" in OS.get_cmdline_user_args():
		verify_replay()
	if "--screenshot" in OS.get_cmdline_user_args():
		if "--end-preview" in OS.get_cmdline_user_args():
			seek(frames.size() - 1)
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var snapshot := get_viewport().get_texture().get_image()
		var screenshot_name := "preview_end.png" if "--end-preview" in OS.get_cmdline_user_args() else "preview.png"
		var destination := ProjectSettings.globalize_path("res://" + screenshot_name)
		var error := snapshot.save_png(destination)
		print("Preview: ", destination, " error=", error)
		get_tree().quit(error)


func setup_theme() -> void:
	theme = Theme.new()
	var font := SystemFont.new()
	font.font_names = PackedStringArray(["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "Arial"])
	theme.default_font = font
	theme.default_font_size = 15
	for kind in ["Label", "Button", "OptionButton", "CheckButton"]:
		theme.set_color("font_color", kind, FG)
	for kind in ["Button", "OptionButton", "CheckButton"]:
		theme.set_color("font_hover_color", kind, CYAN)
		theme.set_stylebox("normal", kind, box(Color("#192635"), BORDER, 8, 11))
		theme.set_stylebox("hover", kind, box(Color("#22374a"), Color("#4a697e"), 8, 11))
		theme.set_stylebox("pressed", kind, box(Color("#153640"), CYAN, 8, 11))
		theme.set_stylebox("focus", kind, box(Color("#22374a"), CYAN, 8, 11))
	theme.set_stylebox("panel", "PopupMenu", box(Color("#162230"), BORDER, 8, 7))
	theme.set_color("font_color", "PopupMenu", FG)
	theme.set_stylebox("slider", "HSlider", box(Color("#2a394d"), Color.TRANSPARENT, 3, 0))
	theme.set_stylebox("grabber_area", "HSlider", box(CYAN, Color.TRANSPARENT, 3, 0))
	theme.set_stylebox("grabber_area_highlight", "HSlider", box(CYAN, Color.TRANSPARENT, 3, 0))


func box(bg: Color, line: Color, radius: int, pad: int) -> StyleBoxFlat:
	var style := StyleBoxFlat.new()
	style.bg_color = bg
	style.set_border_width_all(1)
	style.border_color = line
	style.set_corner_radius_all(radius)
	style.content_margin_left = pad
	style.content_margin_right = pad
	style.content_margin_top = pad * 0.65
	style.content_margin_bottom = pad * 0.65
	return style


func label(parent: Node, title: String, point_size: int, tone: Color = FG) -> Label:
	var item := Label.new()
	item.text = title
	item.add_theme_font_size_override("font_size", point_size)
	item.add_theme_color_override("font_color", tone)
	parent.add_child(item)
	return item


func button(parent: Node, title: String, on_click: Callable) -> Button:
	var item := Button.new()
	item.text = title
	item.pressed.connect(on_click)
	parent.add_child(item)
	return item


func spacing(parent: Node, height: float) -> void:
	var item := Control.new()
	item.custom_minimum_size.y = height
	parent.add_child(item)


func build_interface() -> void:
	var bg := ColorRect.new()
	bg.color = BACK
	bg.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(bg)
	var margin := MarginContainer.new()
	margin.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	for side in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 24)
	add_child(margin)
	var main := VBoxContainer.new()
	main.add_theme_constant_override("separation", 14)
	margin.add_child(main)
	var header := HBoxContainer.new()
	header.add_theme_constant_override("separation", 20)
	main.add_child(header)
	var headline := VBoxContainer.new()
	headline.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	header.add_child(headline)
	label(headline, "钨材料训练回放", 30)
	replay_title = label(headline, "", 14, DIM)
	run_menu = OptionButton.new()
	run_menu.custom_minimum_size.x = 310
	run_menu.item_selected.connect(select_run)
	header.add_child(run_menu)

	var body := HBoxContainer.new()
	body.size_flags_vertical = Control.SIZE_EXPAND_FILL
	body.add_theme_constant_override("separation", 14)
	main.add_child(body)
	var display := PanelContainer.new()
	display.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	display.add_theme_stylebox_override("panel", box(Color("#101a26"), BORDER, 13, 2))
	body.add_child(display)
	build_viewport(display)

	var card := PanelContainer.new()
	card.custom_minimum_size.x = 322
	card.add_theme_stylebox_override("panel", box(PANEL, BORDER, 13, 17))
	body.add_child(card)
	var stack := VBoxContainer.new()
	stack.add_theme_constant_override("separation", 4)
	card.add_child(stack)
	label(stack, "当前记录", 20)
	card_status = label(stack, "载入数据", 15, CYAN)
	card_stage = label(stack, "", 13, DIM)
	card_status.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	card_stage.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	spacing(stack, 7)
	metric_row(stack, "0–3 µm 净出射", "band1")
	metric_row(stack, "稳态峰温", "temp")
	metric_row(stack, "退蚀风险", "risk")
	metric_row(stack, "100 V 电输入", "power")
	metric_row(stack, "300 K 筛查电阻", "cold")
	metric_row(stack, "工程训练回报", "reward")
	metric_row(stack, "改动体素", "cells")
	metric_row(stack, "梯度更新", "updates")
	spacing(stack, 10)
	card_coverage = label(stack, "", 13, DIM)
	card_coverage.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	label(stack, "稳态筛查 · 实际服役寿命待验证", 13, DIM)

	var controls := PanelContainer.new()
	controls.add_theme_stylebox_override("panel", box(PANEL, BORDER, 12, 11))
	main.add_child(controls)
	var bottom := VBoxContainer.new()
	bottom.add_theme_constant_override("separation", 8)
	controls.add_child(bottom)
	var toolbar := HBoxContainer.new()
	toolbar.add_theme_constant_override("separation", 7)
	bottom.add_child(toolbar)
	play_button = button(toolbar, "播放", toggle_play)
	play_button.custom_minimum_size.x = 75
	button(toolbar, "上一步", func(): seek(frame_i - 1))
	button(toolbar, "下一步", func(): seek(frame_i + 1))
	button(toolbar, "回到起点", func(): seek(0))
	button(toolbar, "下一次复评", jump_to_recheck)
	var rate := OptionButton.new()
	for option in ["1 帧/秒", "3 帧/秒", "6 帧/秒", "12 帧/秒"]:
		rate.add_item(option)
	rate.select(1)
	rate.item_selected.connect(func(i): speed = [1.0, 3.0, 6.0, 12.0][i])
	toolbar.add_child(rate)
	filter_button = CheckButton.new()
	filter_button.text = "含未选候选"
	filter_button.toggled.connect(func(_pressed): refresh_frames())
	toolbar.add_child(filter_button)
	var timeline := HBoxContainer.new()
	timeline.add_theme_constant_override("separation", 12)
	bottom.add_child(timeline)
	bar = HSlider.new()
	bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	bar.step = 1
	bar.value_changed.connect(func(value): seek(int(value)))
	timeline.add_child(bar)
	frame_label = label(timeline, "", 13, DIM)
	frame_label.custom_minimum_size.x = 245
	frame_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT


func metric_row(parent: Node, title: String, key: String) -> void:
	var line := HBoxContainer.new()
	line.custom_minimum_size.y = 32
	parent.add_child(line)
	var name := label(line, title, 14, DIM)
	name.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	var readout := label(line, "—", 16)
	readout.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	values[key] = readout


func build_viewport(parent: Node) -> void:
	var display := SubViewportContainer.new()
	display.stretch = true
	parent.add_child(display)
	var world := SubViewport.new()
	world.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	world.msaa_3d = Viewport.MSAA_2X
	display.add_child(world)
	display.gui_input.connect(orbit_input)
	var environment := WorldEnvironment.new()
	environment.environment = Environment.new()
	environment.environment.background_mode = Environment.BG_COLOR
	environment.environment.background_color = Color("#101a26")
	environment.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_color = Color("#b5cee8")
	environment.environment.ambient_light_energy = 0.6
	world.add_child(environment)
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-45, -32, 0)
	light.light_energy = 1.15
	world.add_child(light)
	var rim := DirectionalLight3D.new()
	rim.rotation_degrees = Vector3(-22, 140, 0)
	rim.light_color = Color("#8bcde3")
	rim.light_energy = 0.65
	world.add_child(rim)
	camera = Camera3D.new()
	camera.fov = 39.0
	world.add_child(camera)
	update_camera()
	scene_shapes = Node3D.new()
	world.add_child(scene_shapes)
	change_shapes = Node3D.new()
	world.add_child(change_shapes)
	plane = QuadMesh.new()
	plane.size = Vector2(0.1, 0.1)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color("#afc7d8")
	mat.vertex_color_use_as_albedo = true
	mat.roughness = 0.84
	plane.material = mat

	var grid := ImmediateMesh.new()
	var grid_material := StandardMaterial3D.new()
	grid_material.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	grid_material.albedo_color = Color("#293a4b")
	grid.surface_begin(Mesh.PRIMITIVE_LINES, grid_material)
	for n in range(-9, 10):
		grid.surface_add_vertex(Vector3(n, -0.35, -9))
		grid.surface_add_vertex(Vector3(n, -0.35, 9))
		grid.surface_add_vertex(Vector3(-9, -0.35, n))
		grid.surface_add_vertex(Vector3(9, -0.35, n))
	grid.surface_end()
	var floor_grid := MeshInstance3D.new()
	floor_grid.mesh = grid
	world.add_child(floor_grid)
	for k in range(2):
		var pole := Label3D.new()
		pole.text = "A" if k == 0 else "B"
		pole.position = Vector3(1.7, k * 15.0, 0.0)
		pole.modulate = CYAN if k == 0 else Color("#ffc68f")
		pole.font_size = 38
		pole.pixel_size = 0.018
		pole.outline_size = 4
		pole.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		pole.no_depth_test = true
		world.add_child(pole)
	viewport_overlay = label(display, "", 18, FG)
	viewport_overlay.set_anchors_and_offsets_preset(Control.PRESET_CENTER)
	viewport_overlay.offset_left = -250
	viewport_overlay.offset_right = 250
	viewport_overlay.offset_top = -45
	viewport_overlay.offset_bottom = 45
	viewport_overlay.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	viewport_overlay.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	viewport_overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	viewport_overlay.hide()
	var guide := label(display, "拖动旋转  ·  滚轮缩放  ·  R 重置视角", 13, DIM)
	guide.position = Vector2(15, 12)
	guide.mouse_filter = Control.MOUSE_FILTER_IGNORE
	change_toggle = CheckButton.new()
	change_toggle.text = "标出改动"
	change_toggle.position = Vector2(15, 42)
	change_toggle.button_pressed = true
	change_toggle.toggled.connect(func(_visible):
		if not frames.is_empty():
			show_changes(frames[frame_i]))
	display.add_child(change_toggle)
	var key := label(display, "青色新增  /  橙色移除", 12, DIM)
	key.position = Vector2(22, 87)
	key.mouse_filter = Control.MOUSE_FILTER_IGNORE


func run_name(item: Dictionary) -> String:
	match item.method:
		"active_search": return "主动搜索  /  种子 %d" % int(item.seed)
		"hierarchical_rl": return "分层强化学习  /  种子 %d" % int(item.seed)
		_: return "SAC  /  %.1f mm  /  寿命权重 %.1f  /  种子 %d" % [item.edit_mm, item.weight, item.seed]


func select_run(index: int) -> void:
	if catalog.is_empty():
		return
	run = catalog.runs[index]
	choosing_run = true
	filter_button.visible = run.method != "sac"
	filter_button.set_pressed_no_signal(false)
	choosing_run = false
	playing = false
	play_button.text = "播放"
	refresh_frames()


func refresh_frames() -> void:
	if choosing_run or run.is_empty():
		return
	frames = run.rows.filter(func(row): return row.kind != "candidate" or filter_button.button_pressed)
	bar.max_value = max(0, frames.size() - 1)
	replay_title.text = "0.1 mm 设计实体  ·  真实训练记录"
	var count: int = run.rows.filter(func(row): return row.geometry != null).size()
	card_coverage.text = "%d / %d 条记录有可核对的几何" % [count, run.rows.size()]
	seek(0)


func seek(index: int) -> void:
	if loading_frame or frames.is_empty():
		return
	loading_frame = true
	frame_i = clampi(index, 0, frames.size() - 1)
	bar.set_value_no_signal(frame_i)
	var row: Dictionary = frames[frame_i]
	frame_label.text = "%d / %d 帧  ·  记录 %d" % [frame_i + 1, frames.size(), int(row.step)]
	if run.method == "sac" and row.kind != "initial":
		frame_label.text = "%d / %d 帧  ·  训练步 %d" % [frame_i + 1, frames.size(), int(row.step) - 1]
	card_status.text = KINDS[row.kind]
	if row.get("promoted") != null:
		card_status.text += " · 更新入选结构" if row.promoted else " · 保留原入选结构"
	card_stage.text = str(row.status)
	if row.has("stage"):
		card_stage.text = "%s  ·  %s" % [STAGES.get(row.stage, row.stage), card_stage.text]
	elif row.has("round"):
		card_stage.text = "第 %d 轮  ·  %s" % [row.round, card_stage.text]
	set_value("band1", row, "%.2f W")
	set_value("temp", row, "%.2f K")
	set_value("risk", row, "%.6f")
	set_value("power", row, "%.2f W")
	set_value("cold", row, "%.4f Ω")
	set_value("reward", row, "%.4f")
	set_value("cells", row, "%d 格")
	set_value("updates", row, "%d")
	show_shape(str(row.geometry) if row.geometry != null else "")
	show_changes(row)
	loading_frame = false


func set_value(key: String, row: Dictionary, format: String) -> void:
	var value: Variant = row.get(key)
	values[key].text = "—" if value == null else format % value


func show_shape(digest: String) -> void:
	viewport_overlay.visible = digest.is_empty()
	viewport_overlay.text = "该步只有训练日志\n未保存可确认的三维实体" if digest.is_empty() else ""
	if actual_shape == digest:
		return
	actual_shape = digest
	var wanted := {}
	if not digest.is_empty():
		for key in catalog.meshes[digest]:
			wanted[int(key)] = true
	for key in active_ids.keys():
		if not wanted.has(key):
			instances[key].queue_free()
			instances.erase(key)
	for key in wanted:
		if not active_ids.has(key):
			var child := MultiMeshInstance3D.new()
			child.multimesh = load_chunk(key)
			scene_shapes.add_child(child)
			instances[key] = child
	active_ids = wanted
	while cached_order.size() > 420:
		cache.erase(cached_order.pop_front())


func show_changes(row: Dictionary) -> void:
	for child in change_shapes.get_children():
		child.queue_free()
	var changes: Dictionary = row.get("changes", {})
	change_toggle.disabled = changes.is_empty()
	if not change_toggle.button_pressed or changes.is_empty():
		return
	for key in ["added", "removed"]:
		var cells: Array = changes[key]
		if cells.is_empty():
			continue
		var visual := MultiMeshInstance3D.new()
		visual.multimesh = MultiMesh.new()
		var part := BoxMesh.new()
		part.size = Vector3.ONE * 0.1
		var ink := StandardMaterial3D.new()
		ink.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		ink.no_depth_test = true
		ink.albedo_color = Color("#19e1ff") if key == "added" else Color("#ff8150")
		part.material = ink
		visual.multimesh.mesh = part
		visual.multimesh.transform_format = MultiMesh.TRANSFORM_3D
		visual.multimesh.instance_count = cells.size()
		for i in range(cells.size()):
			var p: Array = cells[i]
			var center := Vector3(p[0] * 0.1 - 3.95, p[2] * 0.1 + 0.05, 3.95 - p[1] * 0.1)
			visual.multimesh.set_instance_transform(i, Transform3D(Basis.IDENTITY, center))
		change_shapes.add_child(visual)


func load_chunk(index: int) -> MultiMesh:
	if cache.has(index):
		cached_order.erase(index)
		cached_order.append(index)
		return cache[index]
	var bytes: Array = catalog.blocks[index]
	chunk_file.seek(int(bytes[0]))
	var packed := chunk_file.get_buffer(int(bytes[1]))
	var count := int(bytes[2])
	var floats := packed.decompress(count * 64, FileAccess.COMPRESSION_DEFLATE).to_float32_array()
	var chunk := MultiMesh.new()
	chunk.transform_format = MultiMesh.TRANSFORM_3D
	chunk.use_colors = true
	chunk.mesh = plane
	chunk.instance_count = count
	chunk.buffer = floats
	cache[index] = chunk
	cached_order.append(index)
	return chunk


func update_camera() -> void:
	var focus := Vector3(0, 7.45, 0)
	camera.position = focus + Vector3(sin(yaw) * cos(pitch), sin(pitch),
		cos(yaw) * cos(pitch)) * distance
	camera.look_at(focus)


func orbit_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT:
		yaw -= event.relative.x * 0.008
		pitch = clampf(pitch + event.relative.y * 0.008, -0.45, 1.25)
		update_camera()
	elif event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			distance = maxf(6.0, distance * 0.92)
			update_camera()
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			distance = minf(60.0, distance * 1.09)
			update_camera()


func jump_to_recheck() -> void:
	for i in range(frame_i + 1, frames.size()):
		if frames[i].kind == "recheck":
			seek(i)
			return


func toggle_play() -> void:
	if frames.is_empty():
		return
	if not playing and frame_i == frames.size() - 1:
		seek(0)
	playing = not playing
	play_button.text = "暂停" if playing else "播放"
	elapsed = 0.0


func _process(delta: float) -> void:
	if not playing:
		return
	elapsed += delta
	if elapsed >= 1.0 / speed:
		elapsed = 0
		if frame_i >= frames.size() - 1:
			toggle_play()
		else:
			seek(frame_i + 1)


func _unhandled_key_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_SPACE: toggle_play()
			KEY_LEFT: seek(frame_i - 1)
			KEY_RIGHT: seek(frame_i + 1)
			KEY_R:
				yaw = 0.88
				pitch = 0.42
				distance = 28.0
				update_camera()


func verify_replay() -> void:
	if catalog.runs.size() != 15 or frames.size() < 4 or instances.is_empty():
		push_error("Pilot replay missing")
		get_tree().quit(1)
		return
	jump_to_recheck()
	if frames[frame_i].kind != "recheck" or active_ids.is_empty():
		push_error("Recheck frame unavailable")
		get_tree().quit(1)
		return
	if frames[frame_i].get("changes", {}).is_empty() or change_shapes.get_child_count() == 0:
		push_error("Expected recorded voxel deltas")
		get_tree().quit(1)
		return
	select_run(catalog.runs.size() - 1)
	for i in range(frames.size()):
		if frames[i].geometry == null:
			seek(i)
			if not viewport_overlay.visible or not instances.is_empty():
				push_error("Missing geometry should be explicit")
				get_tree().quit(1)
				return
			print("Godot replay checks passed")
			get_tree().quit()
			return
	push_error("Expected uncovered SAC records")
	get_tree().quit(1)
