import { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Button,
  ConfigProvider,
  Modal,
  Popconfirm,
  Tooltip,
  message,
} from "antd";
import Bubble from "@ant-design/x/es/bubble";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  Ellipsis,
  MessageSquare,
  PanelLeft,
  PanelRightOpen,
  Plus,
  RotateCcw,
  Settings2,
} from "lucide-react";
import Trace, { time, toolInfo } from "./Trace";
import { example, useSession } from "./session";
import { Composer } from "./Composer";
import "./style.css";

function Mark() {
  return (
    <svg width="32" height="32" viewBox="0 0 36 36" aria-hidden>
      <path
        fill="#6952ef"
        d="M17 2Q18 1.4 19 2L34 10Q36 11 34 12L19 20Q18 20.6 17 20L2 12Q0 11 2 10Z"
      />
      <path
        fill="#967bff"
        d="M6 16L17 22Q18 22.6 19 22L30 16L34 18Q36 19 34 20L19 28Q18 28.6 17 28L2 20Q0 19 2 18Z"
      />
      <path
        fill="#b8a6ff"
        d="M6 24L17 30Q18 30.6 19 30L30 24L34 26Q36 27 34 28L19 36H17L2 28Q0 27 2 26Z"
      />
    </svg>
  );
}
function App() {
  const {
    current,
    chats,
    open,
    create,
    remove,
    config,
    configError,
    offline,
    busy,
    ask,
    send,
    approval,
    selected,
    select,
    setApproval,
  } = useSession();
  const [left, setLeft] = useState(innerWidth > 980);
  const [right, setRight] = useState(innerWidth > 760);
  const [settings, show] = useState(false);
  const [draft, setDraft] = useState("");
  const [info, setInfo] = useState("");
  const [api, holder] = message.useMessage();
  const thread = useRef<HTMLDivElement>(null);
  const turns = current.turns;
  const change = () => {
    setDraft("");
    if (innerWidth <= 980) setLeft(false);
  };
  const start = () => {
    create();
    change();
  };
  useEffect(() => {
    const el = thread.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [current.key, turns.length, busy]);
  useEffect(() => {
    const resize = () => {
      setLeft(innerWidth > 980);
      setRight(innerWidth > 760);
    };
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);
  const submit = (text: string) => {
    if (busy || !config || offline || text.length > 8000 || !text.trim())
      return;
    ask(text);
    setDraft("");
    if (innerWidth > 760) setRight(true);
  };
  const decide = (allow: boolean) => {
    send({ type: "approve", token: approval?.token, allow });
    setApproval(undefined);
  };
  const tool = config?.tools.find((t) => t.name === info);
  return (
    <div className="shell">
      {holder}
      {left && (
        <>
          <div className="shade leftShade" onClick={() => setLeft(false)} />
          <aside className="side">
            <header>
              <Mark />
              <b>Agent Lab</b>
              <button
                aria-label="收起侧栏"
                className="push icon"
                onClick={() => setLeft(false)}
              >
                <PanelLeft size={18} />
              </button>
            </header>
            <button className="new" disabled={busy} onClick={start}>
              <Plus size={18} />
              新建对话
            </button>
            <div className="caption">对话记录</div>
            <nav>
              {chats.map((c) => (
                <div
                  key={c.key}
                  className={"navItem " + (c === current ? "active" : "")}
                >
                  <button
                    disabled={busy}
                    onClick={() => {
                      open(c);
                      change();
                    }}
                  >
                    <MessageSquare size={16} />
                    <span>{c.title}</span>
                  </button>
                  <Popconfirm
                    title="删除这段对话？长期记忆将保留。"
                    okText="删除"
                    cancelText="取消"
                    onConfirm={() => remove(c)}
                  >
                    <button
                      className="icon"
                      aria-label="删除对话"
                      disabled={busy || offline || !config}
                    >
                      <Ellipsis size={16} />
                    </button>
                  </Popconfirm>
                </div>
              ))}
            </nav>
            <div className="caption">可用工具</div>
            <div className="tools">
              {config?.tools.map((t) => {
                const { icon: Icon, title, color } = toolInfo(t.name);
                return (
                  <button key={t.name} onClick={() => setInfo(t.name)}>
                    <span className={"badge " + color}>
                      <Icon size={15} />
                    </span>
                    {title}
                    <ChevronRight className="push" size={14} />
                  </button>
                );
              })}
            </div>
            <button className="config" onClick={() => show(true)}>
              <Settings2 size={17} />
              记忆与配置
              <span className={"dot push " + (offline ? "red" : "")} />
            </button>
          </aside>
        </>
      )}
      <main>
        <header>
          {!left && (
            <button
              className="icon"
              aria-label="打开侧栏"
              onClick={() => setLeft(true)}
            >
              <PanelLeft size={18} />
            </button>
          )}
          <strong>{current.title}</strong>
          <button className="model push" onClick={() => show(true)}>
            <Cpu size={15} />
            {configError
              ? "配置未完成"
              : offline
                ? "已断开"
                : (config?.model ?? "连接中")}
            <ChevronDown size={14} />
          </button>
          <button
            className="icon"
            aria-label="新建对话"
            onClick={start}
            disabled={busy}
          >
            <Plus size={19} />
          </button>
          {!right && (
            <button
              className="icon"
              aria-label="查看运行过程"
              onClick={() => setRight(true)}
            >
              <PanelRightOpen size={18} />
            </button>
          )}
        </header>
        <div className="thread" ref={thread}>
          {configError && (
            <section className="welcome">
              <Mark />
              <h2>需要配置模型</h2>
              <p>{configError}</p>
              <p>保存后刷新页面即可重新连接。</p>
              <button onClick={() => location.reload()}>
                重新连接
                <RotateCcw size={16} />
              </button>
            </section>
          )}
          {!turns.length && config && (
            <section className="welcome">
              <Mark />
              <h2>有什么可以帮你？</h2>
              {[
                example,
                "计算 (128 + 256) × 3",
                "联网搜索 Python 最新发布信息",
              ].map((q) => (
                <button key={q} onClick={() => submit(q)}>
                  {q}
                  <ChevronRight size={15} />
                </button>
              ))}
            </section>
          )}
          {turns.map((t, i) => (
            <article key={i}>
              <Bubble
                placement="end"
                content={t.question}
                className="question"
                styles={{
                  content: {
                    background: "#f0edff",
                    color: "#302a50",
                    borderRadius: "16px 16px 4px 16px",
                    padding: "12px 17px",
                    whiteSpace: "pre-wrap",
                  },
                }}
              />
              <div className="agentTitle">
                <Mark />
                <strong>Agent Lab</strong>
              </div>
              <div className="reply">
                {t.answer && !t.steps.length ? (
                  <span className="run">历史回答</span>
                ) : (
                  <button
                    className="run"
                    onClick={() => {
                      select(i);
                      setRight(true);
                    }}
                  >
                    <Activity size={15} />
                    {t.answer
                      ? "运行完成"
                      : t.error
                        ? "运行结束"
                        : "正在运行"}{" "}
                    · {t.steps.length} 个步骤{" "}
                    {t.ms !== undefined ? " · " + time(t.ms) : ""}
                    <ChevronRight size={14} />
                  </button>
                )}
                {t.answer ? (
                  <>
                    <div className="markdown">
                      <Markdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          img: () => null,
                          a: (props) => (
                            <a {...props} target="_blank" rel="noreferrer" />
                          ),
                        }}
                      >
                        {t.answer}
                      </Markdown>
                    </div>
                    <div className="actions">
                      <Tooltip title="复制回答">
                        <button
                          className="icon"
                          aria-label="复制回答"
                          onClick={async () => {
                            await navigator.clipboard.writeText(t.answer!);
                            api.success("已复制");
                          }}
                        >
                          <Copy size={15} />
                        </button>
                      </Tooltip>
                      <Tooltip title="再次提问">
                        <button
                          className="icon"
                          aria-label="再次提问"
                          onClick={() => submit(t.question)}
                          disabled={busy}
                        >
                          <RotateCcw size={15} />
                        </button>
                      </Tooltip>
                    </div>
                  </>
                ) : t.error ? (
                  <p className="error">{t.error}</p>
                ) : (
                  <div className="pendingText">
                    {t.steps.at(-1)?.type === "tool"
                      ? "正在执行工具"
                      : "正在等待模型响应"}
                    …
                  </div>
                )}
              </div>
            </article>
          ))}
        </div>
        <footer>
          {configError ? null : offline ? (
            <button className="error" onClick={() => location.reload()}>
              {configError || "连接已断开"}，点击重新加载
            </button>
          ) : (
            <Composer
              draft={draft}
              setDraft={setDraft}
              submit={submit}
              busy={busy}
              config={config}
              setInfo={setInfo}
              stop={() => send({ type: "stop" })}
            />
          )}
          <div className="hint">AI 生成内容请核实 · 成功问答保存在本机</div>
        </footer>
      </main>
      {right && (
        <>
          <div className="shade rightShade" onClick={() => setRight(false)} />
          <Trace
            key={current.key + selected}
            index={selected}
            turn={turns[selected]}
            close={() => setRight(false)}
          />
        </>
      )}
      <Modal
        title="记忆与配置"
        open={settings}
        onCancel={() => show(false)}
        footer={null}
      >
        {config && (
          <>
            <h3>长期记忆 · {config.notes.length}/20</h3>
            <p>
              Agent 会自动提取长期偏好和稳定信息。记忆在本机对话间共享，每次提问都会发送给模型。
            </p>
            {config.notes.map((n) => (
              <div
                key={n.id}
                style={{ display: "flex", alignItems: "center", gap: 12 }}
              >
                <span style={{ flex: 1, overflowWrap: "anywhere" }}>
                  {n.content}
                </span>
                <Popconfirm
                  title="删除这条长期记忆？"
                  okText="删除"
                  cancelText="取消"
                  onConfirm={() => send({ type: "forget", id: n.id })}
                >
                  <Button disabled={busy || offline} type="link" danger>
                    删除
                  </Button>
                </Popconfirm>
              </div>
            ))}
            <h3>运行配置</h3>
            <p>会话自动保存，模型每次读取最近 10 轮问答。</p>
            <p>
              DeepSeek 联网搜索 ·{" "}
              {config.deepseek ? "已配置" : "请在 .env 中填写 DEEPSEEK_API_KEY"}
            </p>
          </>
        )}
        {config && (
          <p>
            模型　{config.model}　·　每轮最多 {config.limit} 次模型调用
          </p>
        )}
        <p>
          在项目根目录的 .env 中配置 LLM_API_KEY、LLM_BASE_URL 和
          LLM_MODEL，重启服务生效。
        </p>
        <p>启用 Bash 需要 ENABLE_BASH=true。每条命令都需要你确认后才会执行。</p>
      </Modal>
      <Modal
        title={tool?.name}
        open={!!tool}
        onCancel={() => setInfo("")}
        footer={null}
      >
        <p>{tool?.description}</p>
        <pre>{JSON.stringify(tool?.parameters, null, 2)}</pre>
      </Modal>
      <Modal
        title="允许在本机执行 Bash 命令？"
        open={!!approval}
        okText="允许执行"
        cancelText="拒绝"
        onOk={() => decide(true)}
        onCancel={() => decide(false)}
      >
        <pre>{approval?.command}</pre>请核对命令，60 秒内未确认将自动拒绝。
      </Modal>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <ConfigProvider
    theme={{
      token: {
        colorPrimary: "#6b50ed",
        fontFamily: "inherit",
        borderRadius: 10,
      },
    }}
  >
    <App />
  </ConfigProvider>,
);
