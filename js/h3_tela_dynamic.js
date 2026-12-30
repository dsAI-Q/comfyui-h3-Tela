// comfyui-h3-Tela：
//  1) 参考图 / 参考视频 / 参考音频：连上一个才长出下一个；
//  2) 已弃用的旧控件（路径框、旧 LoRA 槽）填了才显示，空的不占地方；
//  3) 空值兜底：工作流或批处理工具把下拉框/数字框写成空值时，自动补回默认值；
//  4) 多行提示词框是网页控件，ComfyUI 的悬停提示不画它，用浏览器自带的提示补上。
import { app } from "../../scripts/app.js";

const REFERENCE_INPUTS = [
  { prefix: "参考图", type: "IMAGE", max: 9 },
  { prefix: "参考视频", type: "VIDEO", max: 3 },
  { prefix: "参考音频", type: "AUDIO", max: 3 },
];
const LORA_NONE = "不挂 LoRA";
const LORA_COUNT = 4;
const SAMPLER = "DsaiH3TelaSampler";
const NODE_NAMES = [SAMPLER, "DsaiH3TelaLoraLoader", "DsaiH3TelaRuntime"];
// 批处理工具没填参数时可能写进来的「空值」
const EMPTY_WORDS = ["", "none", "null", "undefined", "nan"];
// 节点定义里的输入规格（required/optional），按节点名存一份
const SPECS = {};

function slotIndex(name, prefix) {
  if (!name.startsWith(prefix)) return 0;
  const rest = name.slice(prefix.length);
  return /^\d+$/.test(rest) ? parseInt(rest, 10) : 0;
}

// removeExtras=false 用于工作流加载后：只补输入，不删（删了会丢连线）
function ensureReferenceInputs(node, removeExtras) {
  for (const { prefix, type, max } of REFERENCE_INPUTS) {
    let highestConnected = 0;
    for (const input of node.inputs || []) {
      const index = slotIndex(input.name, prefix);
      if (index && input.link != null) highestConnected = Math.max(highestConnected, index);
    }
    const keep = Math.max(1, Math.min(max, highestConnected + (highestConnected >= max ? 0 : 1)));

    if (removeExtras) {
      for (let i = (node.inputs || []).length - 1; i >= 0; i--) {
        const input = node.inputs[i];
        const index = slotIndex(input.name, prefix);
        if (index && input.link == null && index > keep) node.removeInput(i);
      }
    }
    for (let index = 1; index <= keep; index++) {
      const name = prefix + index;
      if (!node.inputs.some((input) => input.name === name)) node.addInput(name, type);
    }
  }
}

function hideWidget(widget, hidden) {
  if (!widget) return;
  if (hidden) {
    if (!widget.__h3Hidden) {
      // 记住原来的实现；ComfyUI 很多控件本身没有 computeSize（undefined），
      // 这种情况恢复时要删掉我们加的覆盖，不然会永远隐藏下去。
      widget.__h3OrigComputeSize = widget.computeSize;
      widget.__h3Hidden = true;
    }
    widget.computeSize = () => [0, -4];
  } else if (widget.__h3Hidden) {
    if (typeof widget.__h3OrigComputeSize === "function") widget.computeSize = widget.__h3OrigComputeSize;
    else delete widget.computeSize;
    widget.__h3Hidden = false;
  }
}

function hasValue(widget) {
  const value = String(widget?.value ?? "").trim();
  return value !== "" && value !== LORA_NONE;
}

function refreshLegacyWidgets(node) {
  const widgets = node.widgets || [];
  const find = (name) => widgets.find((w) => w.name === name);

  // 旧版路径框：填了才显示（还能用），空的不占地方
  for (const prefix of ["参考视频", "参考音频"]) {
    for (let index = 1; index <= 3; index++) {
      const widget = find(prefix + index + "路径");
      if (widget) hideWidget(widget, !String(widget.value || "").trim());
    }
  }

  // 旧版 LoRA 槽：选了才显示，上一个选了才长出下一个。
  // 隐藏的槽一定是「不挂 LoRA」，不会出现看不见却悄悄生效的 LoRA。
  let anyLora = (node.inputs || []).some((input) => input.name === "LoRA栈" && input.link != null);
  let previousSet = false;
  for (let index = 1; index <= LORA_COUNT; index++) {
    const name = find("LoRA" + index);
    if (!name) continue;
    if (!name.__loraHooked) {
      // 有些前端不触发 onWidgetChanged，直接挂到控件自己的回调上更稳
      const original = name.callback;
      name.callback = function () {
        const result = original?.apply(this, arguments);
        setTimeout(() => refresh(node, false), 0);
        return result;
      };
      name.__loraHooked = true;
    }
    const set = hasValue(name);
    const show = set || previousSet;
    hideWidget(name, !show);
    hideWidget(find("LoRA" + index + "强度"), !show);
    hideWidget(find("LoRA" + index + "模式"), !show);
    if (set) anyLora = true;
    previousSet = set;
  }

  // LoRA 模式只在真的挂了 LoRA 时才有意义
  const mode = find("LoRA模式");
  if (mode) hideWidget(mode, !anyLora);
}

function isBlank(value) {
  if (value === null || value === undefined) return true;
  return typeof value === "string" && EMPTY_WORDS.includes(value.trim().toLowerCase());
}

function optionsOf(info) {
  const options = Array.isArray(info) ? info[1] : null;
  return options && typeof options === "object" && !Array.isArray(options) ? options : {};
}

// 只补「空值」，非空的非法值不改：那种情况后端会报清楚的错（Value not in list）
function normalizeBlankWidgets(node) {
  const spec = SPECS[node.type];
  if (!spec) return;
  const widgets = node.widgets || [];
  for (const section of ["required", "optional"]) {
    const group = spec[section] || {};
    for (const name of Object.keys(group)) {
      const info = group[name];
      if (!Array.isArray(info)) continue;
      const widget = widgets.find((w) => w.name === name);
      if (!widget) continue; // 连线型输入没有控件
      const kind = info[0];
      const options = optionsOf(info);
      let replacement;
      if (Array.isArray(kind)) {
        if (!kind.length || !isBlank(widget.value)) continue;
        replacement = kind.includes(options.default) ? options.default : kind[0];
      } else if (kind === "INT" || kind === "FLOAT") {
        const broken = typeof widget.value === "number" && !Number.isFinite(widget.value);
        if (!isBlank(widget.value) && !broken) continue;
        if (typeof options.default !== "number") continue;
        replacement = options.default;
      } else if (kind === "STRING") {
        const empty = options.multiline ? widget.value == null : isBlank(widget.value);
        if (!empty) continue;
        replacement = options.default ?? "";
      } else {
        continue;
      }
      if (widget.value === replacement) continue;
      widget.value = replacement;
      try {
        widget.callback?.(replacement);
      } catch (error) {
        console.warn("[comfyui-h3-Tela] widget callback:", error);
      }
    }
  }
}

// ComfyUI 的悬停提示只画它自己画的控件，多行文本框是网页控件，得用浏览器自带的提示。
// Vue 渲染器会自己画提示，这时不要 title，免得出现两个。
function applyDomTooltips(node) {
  if (window.LiteGraph?.vueNodesMode) return;
  const spec = SPECS[node.type];
  if (!spec) return;
  for (const section of ["required", "optional"]) {
    const group = spec[section] || {};
    for (const name of Object.keys(group)) {
      const text = optionsOf(group[name]).tooltip;
      if (!text) continue;
      const widget = (node.widgets || []).find((w) => w.name === name);
      const element = widget?.element || widget?.inputEl;
      if (!element || element.__h3Tooltip) continue;
      element.__h3Tooltip = text;
      element.title = text;
      // 打字时别让提示盖住文字
      element.addEventListener("focus", () => {
        element.title = "";
      });
      element.addEventListener("blur", () => {
        element.title = element.__h3Tooltip;
      });
    }
  }
}

// 多行提示词是网页控件，ComfyUI 会让它吃掉节点剩余的竖直空间，
// 结果就是节点越拉越高、最后几行控件被挤到节点外面（点不到）。
// 这里把提示词框高度固定住，再按所有控件累加算出节点该有多高。
const PROMPT_HEIGHT = 140;

function clampPromptWidget(node) {
  const widget = (node.widgets || []).find((w) => w.name === "提示词");
  if (!widget) return;
  const element = widget.element || widget.inputEl;
  if (element) {
    const want = PROMPT_HEIGHT + "px";
    if (element.style.height !== want) {
      element.style.height = want;
      element.style.minHeight = want;
      element.style.maxHeight = want;
    }
  }
  widget.computeSize = () => [node.size[0], PROMPT_HEIGHT];
}

function contentHeight(node) {
  // 别自己算行数（node.inputs 里混着一堆「控件型输入」，会算出一大块空白），
  // 直接看上一帧画出来的位置：最后一个控件底边 + 一点余量。
  // 提示词框高度是固定的，所以行位置不会随节点高度变——量一次就稳定。
  let bottom = 0;
  for (const widget of node.widgets || []) {
    if (widget.__h3Hidden) continue;
    if (typeof widget.last_y === "number" && widget.last_y > 0) {
      bottom = Math.max(bottom, widget.last_y + 24);
    }
  }
  return bottom > 0 ? Math.ceil(bottom + 12) : 0;
}

// 节点刚建出来时，提示词框还没被压到固定高度，ComfyUI 先按「超高的文本框」把节点撑很高，
// 这一瞬间量到的 last_y 全是旧位置（实测会算出 1564px，而真正需要的只有 946px）。
// 所以压好提示词框以后要再量两轮，等控件按新高度重排完，再把多余的空白收掉。
function fitHeight(node) {
  clampPromptWidget(node);
  const height = contentHeight(node);
  if (height > 0 && Math.abs((node.size?.[1] ?? 0) - height) > 8) {
    node.setSize([node.size[0], height]);
    node.setDirtyCanvas?.(true, true);
    return true;
  }
  return false;
}

function refitSoon(node, delays = [120, 400, 900]) {
  for (const delay of delays) {
    setTimeout(() => {
      try {
        if (node.size && !node.flags?.collapsed) fitHeight(node);
      } catch (error) {
        console.warn("[comfyui-h3-Tela] refit:", error);
      }
    }, delay);
  }
}

function refresh(node, removeExtras) {
  try {
    normalizeBlankWidgets(node);
    if (node.type === SAMPLER) {
      ensureReferenceInputs(node, removeExtras);
      refreshLegacyWidgets(node);
      applyWindowWidgets(node);
      applyFrameCountWidgets(node);
    }
    applyDomTooltips(node);
    clampPromptWidget(node);
    fitHeight(node);
    refitSoon(node);
    node.setDirtyCanvas?.(true, true);
  } catch (error) {
    console.warn("[comfyui-h3-Tela] dynamic inputs:", error);
  }
}

// 「分段数量 = 1（不分段）」时，重叠帧/混合/锚点根本不会传给 tela（分窗由引擎决定），
// 还摆着能填会误导人。这里直接置灰（ComfyUI 会把 disabled 的控件画成半透明、也点不到）。
function applyWindowWidgets(node) {
  if (node.type !== SAMPLER) return;
  const find = (name) => (node.widgets || []).find((w) => w.name === name);
  const frames = find("分段数量");
  const value = frames ? String(frames.value ?? "").trim() : "";
  const auto = value === "" || Number(value) <= 1;
  let changed = false;
  for (const name of ["重叠帧数", "窗口混合", "窗口锚点"]) {
    const widget = find(name);
    if (!widget) continue;
    const want = auto;
    if (widget.disabled !== want) { widget.disabled = want; changed = true; }
    if (widget.syncLiveDisabled) widget.syncLiveDisabled();
  }
  if (changed) node.updateComputedDisabled?.();
}

// 「视频总帧数」接了线或填了 >0 会覆盖「时长秒」（成片按总帧数出）。
// 两个都摆着能填会让人以为时长还在起作用：总帧数生效时把「时长秒」置灰。
function applyFrameCountWidgets(node) {
  if (node.type !== SAMPLER) return;
  const find = (name) => (node.widgets || []).find((w) => w.name === name);
  const seconds = find("时长秒");
  if (!seconds) return;
  const linked = (node.inputs || []).some(
    (input) => input.name === "视频总帧数" && input.link != null,
  );
  const total = find("视频总帧数");
  const raw = total ? String(total.value ?? "").trim() : "";
  const value = raw === "" ? 0 : Number(raw);
  const active = linked || (Number.isFinite(value) && value > 0);
  let changed = false;
  if (seconds.disabled !== active) {
    seconds.disabled = active;
    changed = true;
  }
  if (seconds.syncLiveDisabled) seconds.syncLiveDisabled();
  if (changed) node.updateComputedDisabled?.();
}

app.registerExtension({
  name: "dsai.h3.tela.dynamic",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_NAMES.includes(nodeData.name)) return;
    SPECS[nodeData.name] = nodeData.input;

    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onCreated?.apply(this, arguments);
      setTimeout(() => refresh(this, true), 0);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      setTimeout(() => refresh(this, false), 50);
      return result;
    };

    const onResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function () {
      const result = onResize?.apply(this, arguments);
      if (nodeData.name === SAMPLER) setTimeout(() => clampPromptWidget(this), 0);
      return result;
    };

    if (nodeData.name !== SAMPLER) return;

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const result = onConnectionsChange?.apply(this, arguments);
      setTimeout(() => refresh(this, true), 0);
      return result;
    };

    const onWidgetChanged = nodeType.prototype.onWidgetChanged;
    nodeType.prototype.onWidgetChanged = function () {
      const result = onWidgetChanged?.apply(this, arguments);
      setTimeout(() => refresh(this, false), 0);
      return result;
    };
  },
});
