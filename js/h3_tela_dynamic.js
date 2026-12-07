// comfyui-h3-Tela：参考图1 连上后自动出图2…；参考视频/音频填了上一段再出下一段。
import { app } from "../../scripts/app.js";

const IMAGE_PREFIX = "参考图";
const VIDEO_PREFIX = "参考视频";
const AUDIO_PREFIX = "参考音频";
const LORA_NONE = "不挂 LoRA";
const LORA_COUNT = 4;

function nextIndex(name, prefix) {
  if (!name.startsWith(prefix)) return 0;
  const rest = name.slice(prefix.length);
  return /^\d+$/.test(rest) ? parseInt(rest, 10) : 0;
}

// removeExtras=false 用于工作流加载后：只补输入，不删（删了会丢连线）
function ensureImageInputs(node, removeExtras) {
  let highestConnected = 0;
  for (const input of node.inputs || []) {
    const index = nextIndex(input.name, IMAGE_PREFIX);
    if (index && input.link != null) highestConnected = Math.max(highestConnected, index);
  }
  const keep = Math.max(1, Math.min(9, highestConnected + (highestConnected >= 9 ? 0 : 1)));

  if (removeExtras) {
    for (let i = (node.inputs || []).length - 1; i >= 0; i--) {
      const input = node.inputs[i];
      const index = nextIndex(input.name, IMAGE_PREFIX);
      if (index && input.link == null && index > keep) node.removeInput(i);
    }
  }
  for (let index = 1; index <= keep; index++) {
    const name = IMAGE_PREFIX + index;
    if (!node.inputs.some((input) => input.name === name)) node.addInput(name, "IMAGE");
  }
}

function hideWidget(node, widget, hidden) {
  if (!widget) return;
  if (widget.__origComputeSize === undefined) widget.__origComputeSize = widget.computeSize;
  if (hidden) widget.computeSize = () => [0, -4];
  else if (widget.__origComputeSize) widget.computeSize = widget.__origComputeSize;
}

function ensurePathWidgets(node) {
  for (const [prefix, count] of [[VIDEO_PREFIX, 3], [AUDIO_PREFIX, 3]]) {
    let previousFilled = true;
    for (let index = 1; index <= count; index++) {
      const widget = (node.widgets || []).find((w) => w.name === prefix + index);
      if (!widget) continue;
      hideWidget(node, widget, !previousFilled);
      previousFilled = previousFilled && String(widget.value || "").trim().length > 0;
    }
  }
}

function ensureLoraSlots(node) {
  // 只有 LoRA1 常显；选了一个才长出下一个，最多 LORA_COUNT 个
  const widgets = node.widgets || [];
  let previousFilled = true;
  for (let index = 1; index <= LORA_COUNT; index++) {
    const name = widgets.find((w) => w.name === "LoRA" + index);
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
    const hidden = index > 1 && !previousFilled;
    if (hidden && String(name.value || "") !== LORA_NONE) {
      // 看不见的槽不能悄悄生效：收起来就清成「不挂 LoRA」
      name.value = LORA_NONE;
      const strength = widgets.find((w) => w.name === "LoRA" + index + "强度");
      if (strength) strength.value = 1.0;
    }
    hideWidget(node, name, hidden);
    hideWidget(node, widgets.find((w) => w.name === "LoRA" + index + "强度"), hidden);
    hideWidget(node, widgets.find((w) => w.name === "LoRA" + index + "模式"), hidden);
    const value = String(name.value || "");
    previousFilled = previousFilled && value.trim() !== "" && value !== LORA_NONE;
  }
}

function refresh(node, removeExtras) {
  try {
    ensureImageInputs(node, removeExtras);
    ensurePathWidgets(node);
    ensureLoraSlots(node);
    const size = node.computeSize ? node.computeSize() : null;
    if (size) node.setSize([Math.max(node.size[0], size[0]), size[1]]);
    node.setDirtyCanvas?.(true, true);
  } catch (error) {
    console.warn("[comfyui-h3-Tela] dynamic inputs:", error);
  }
}

app.registerExtension({
  name: "dsai.h3.tela.dynamic",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "DsaiH3TelaSampler") return;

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
