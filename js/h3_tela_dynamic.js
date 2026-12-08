// comfyui-h3-Tela：
//  1) 参考图 / 参考视频 / 参考音频：连上一个才长出下一个；
//  2) 已弃用的旧控件（路径框、旧 LoRA 槽）填了才显示，空的不占地方。
import { app } from "../../scripts/app.js";

const REFERENCE_INPUTS = [
  { prefix: "参考图", type: "IMAGE", max: 9 },
  { prefix: "参考视频", type: "VIDEO", max: 3 },
  { prefix: "参考音频", type: "AUDIO", max: 3 },
];
const LORA_NONE = "不挂 LoRA";
const LORA_COUNT = 4;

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
  if (widget.__origComputeSize === undefined) widget.__origComputeSize = widget.computeSize;
  if (hidden) widget.computeSize = () => [0, -4];
  else if (widget.__origComputeSize) widget.computeSize = widget.__origComputeSize;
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

function refresh(node, removeExtras) {
  try {
    ensureReferenceInputs(node, removeExtras);
    refreshLegacyWidgets(node);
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
