# 从设计决策到页面使用

以下用“保存草稿”展示如何编写一条能落地的规范。名称和取值仅用于演示，接入项目时使用实际主题与组件 API。

## 先说明选择

编辑器中，保存草稿是当前唯一的完成动作，使用主按钮。若同一操作区提供更重要的“发布”，保存草稿降为次要按钮。两个动作都通过文字说明结果。

## 定义主题与组件的边界

下面是没有现成主题系统时的 CSS 片段。两种主题都提供动作前景、背景、悬停和焦点颜色。字号继承页面，空间值来自基础刻度。

```css
:root {
  --space-2: 0.5rem;
  --space-4: 1rem;
  --action-fill: #18543a;
  --action-text: #fff;
  --action-hover: #103e2b;
  --focus-ring: #6432ad;
}
[data-theme="dark"] {
  --action-fill: #9de8bf;
  --action-text: #102b20;
  --action-hover: #b9f5d3;
  --focus-ring: #dfc4ff;
}
.button-primary {
  font: inherit;
  padding: var(--space-2) var(--space-4);
  background: var(--action-fill);
  color: var(--action-text);
  border: 0;
}
.button-primary:enabled:hover { background: var(--action-hover); }
.button-primary:focus-visible { outline: 3px solid var(--focus-ring); outline-offset: 3px; }
.button-primary:disabled { cursor: not-allowed; }
```

## 给调用者的用法

在编辑表单中使用原生提交按钮。已有组件库时，文档展示项目的实际按钮调用方式。页面不直接选择颜色。

```html
<button class="button-primary" type="submit">保存草稿</button>
<span role="status"></span>
```

表单负责请求和防重。保存中禁用重复提交，状态区显示“正在保存”。成功后显示“草稿已保存”。失败时恢复按钮、保留内容并给出重试方式。示例只展示标记与样式，异步逻辑由项目实现。

## 如何验证这条规则

- 切换主题，检查实际背景上的文字和焦点轮廓。键盘操作可以触发提交并感知结果。
- 临时更改主动作背景，确认所有主按钮同步更新，次要按钮及状态提示保持原色。
- 模拟保存失败，确认输入保留、能够重试。加入“发布”后，检查两个动作的主次关系。
