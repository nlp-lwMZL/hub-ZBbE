import { useState } from "react";
import {
  Activity,
  Bot,
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Clock3,
  Brain,
  Database,
  Globe,
  LoaderCircle,
  PanelRightClose,
  Plug,
  Terminal,
  Wrench,
} from "lucide-react";
import type { Step, Turn } from "./session";

export function toolInfo(name: string) {
  switch (name) {
    case "save_memory":
      return { icon: Brain, title: "保存长期记忆", color: "purple" };
    case "calculator":
      return { icon: Calculator, title: "计算器", color: "orange" };
    case "rag_search":
      return { icon: Database, title: "知识库检索", color: "blue" };
    case "web_search":
      return { icon: Globe, title: "联网搜索", color: "blue" };
    case "bash":
      return { icon: Terminal, title: "Bash", color: "orange" };
    default:
      return { icon: Plug, title: name, color: "blue" };
  }
}
export function time(ms?: number) {
  return ms === undefined
    ? "…"
    : ms >= 1000
      ? (ms / 1000).toFixed(2) + " s"
      : ms + " ms";
}
function pretty(value: unknown) {
  if (typeof value === "string") {
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch {
      return value;
    }
  }
  return JSON.stringify(value, null, 2);
}
function EventRow({ s, failed }: { s: Step; failed: boolean }) {
  const isModel = s.type === "model";
  const [open, toggle] = useState(false);
  const {
    icon: Icon,
    title,
    color,
  } = isModel
    ? { icon: Bot, title: "模型调用 " + s.round, color: "purple" }
    : toolInfo(s.name!);
  const waiting = s.ms === undefined;
  const error = (failed && waiting) || String(s.output).startsWith("工具错误");
  const reply = s.output as
    | { tool_calls?: unknown[]; content?: string }
    | undefined;
  return (
    <div className="event">
      <span className={"badge " + color}>
        <Icon size={17} />
      </span>
      <div className="eventBody">
        <button
          className="row"
          onClick={() => toggle(!open)}
          aria-expanded={open}
        >
          <strong>{title}</strong>
          {open ? <ChevronDown /> : <ChevronRight />}
          <span className="push duration">{error ? "失败" : time(s.ms)}</span>
          {error ? (
            <CircleAlert color="#d74444" />
          ) : waiting ? (
            <LoaderCircle className="spin" />
          ) : (
            <Check color="#0eb582" strokeWidth={2.6} />
          )}
        </button>
        <div className="sub">
          {isModel
            ? s.count +
              " 条消息 · " +
              (waiting
                ? failed
                  ? "已中断"
                  : "等待响应"
                : reply?.tool_calls?.length
                  ? "请求调用工具"
                  : "生成最终回答")
            : s.name}
        </div>
        {!open && !isModel && (
          <button className="preview" onClick={() => toggle(true)}>
            <span>输入</span>
            <code>{s.args}</code>
            {!waiting && (
              <>
                <span>输出</span>
                <code>{String(s.output)}</code>
              </>
            )}
          </button>
        )}
        {open && (
          <div className="detail">
            {isModel ? (
              <>
                <b>请求消息</b>
                <pre>{pretty(s.messages)}</pre>
              </>
            ) : (
              <>
                <b>调用 ID</b>
                <code>{s.id}</code>
                <b>输入参数</b>
                <pre>{pretty(s.args)}</pre>
              </>
            )}
            {!waiting && (
              <>
                <b>{isModel ? "模型响应" : "执行结果"}</b>
                <pre>{pretty(s.output)}</pre>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
export default function Trace({
  turn,
  index,
  close,
}: {
  turn?: Turn;
  index: number;
  close: () => void;
}) {
  const tools = turn?.steps.filter((s) => s.type === "tool").length ?? 0;
  return (
    <aside className="trace">
      <header>
        <Activity size={19} color="#7056ee" />
        <strong>运行过程</strong>
        <button className="icon push" onClick={close} aria-label="收起运行过程">
          <PanelRightClose size={18} />
        </button>
      </header>
      {!turn ? (
        <div className="empty">发送消息后，在这里查看每一步调用</div>
      ) : turn.answer && !turn.steps.length ? (
        <div className="empty">历史对话仅保存问答，未保存运行过程</div>
      ) : (
        <div className="traceScroll">
          <div className="summary">
            <div className="row">
              <strong>第 {index + 1} 轮对话</strong>
              <span
                className={
                  "status push " +
                  (turn.error ? "failed" : turn.answer ? "ok" : "pending")
                }
              >
                {turn.error ? "未完成" : turn.answer ? "已完成" : "运行中"}
              </span>
            </div>
            <div className="metrics">
              <span>
                <Bot />
                模型 {turn.steps.length - tools} 次
              </span>
              <span>
                <Wrench />
                工具 {tools} 次
              </span>
              <span>
                <Clock3 />
                {time(turn.ms)}
              </span>
            </div>
          </div>
          {turn.steps.map((s, i) => (
            <EventRow key={i} s={s} failed={!!turn.error} />
          ))}
        </div>
      )}
    </aside>
  );
}
