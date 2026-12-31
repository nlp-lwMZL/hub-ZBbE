import { useEffect, useRef, useState } from "react";

export const example = "查本地知识库，概括课程安排并标注出处。";
export interface Config {
  model: string;
  deepseek: boolean;
  notes: { id: number; content: string }[];
  limit: number;
  tools: { name: string; description: string; parameters: object }[];
}
export interface Step {
  type: "model" | "tool";
  round?: number;
  count?: number;
  messages?: unknown[];
  name?: string;
  args?: string;
  id?: string;
  ms?: number;
  output?: unknown;
}
export interface Turn {
  question: string;
  steps: Step[];
  answer?: string;
  error?: string;
  ms?: number;
}
export interface Chat {
  key: string;
  title: string;
  turns: Turn[];
}
const blank = (): Chat => ({
  key: crypto.randomUUID(),
  title: "新对话",
  turns: [],
});
export function useSession() {
  const [chats, setChats] = useState<Chat[]>([blank()]);
  const [key, setKey] = useState(chats[0].key);
  const [selected, select] = useState(0);
  const [config, setConfig] = useState<Config>();
  const [approval, setApproval] = useState<{
    command: string;
    token: string;
  }>();
  const [configError, setConfigError] = useState("");
  const [offline, setOffline] = useState(false);
  const [busy, setBusy] = useState(false);
  const socket = useRef<WebSocket | null>(null);
  const current = chats.find((c) => c.key === key)!;
  const send = (data: object) => socket.current?.send(JSON.stringify(data));
  function ask(question: string, chat = current) {
    question = question.trim();
    if (!question || busy || socket.current?.readyState !== 1) return;
    setBusy(true);
    select(chat.turns.length);
    setChats((all) =>
      all.map((c) =>
        c.key === chat.key
          ? {
              ...c,
              title: c.turns.length ? c.title : question.slice(0, 24),
              turns: [...c.turns, { question, steps: [] }],
            }
          : c,
      ),
    );
    send({ type: "ask", key: chat.key, question });
  }
  useEffect(() => {
    const ws = new WebSocket("ws://" + location.host + "/api/chat");
    socket.current = ws;
    // 同一连接只运行一个任务，更新最后一个未结束的回合。
    function update(fn: (t: Turn) => Turn) {
      setChats((all) =>
        all.map((c) => {
          const t = c.turns.at(-1);
          if (!t || t.answer || t.error) return c;
          return { ...c, turns: [...c.turns.slice(0, -1), fn(t)] };
        }),
      );
    }
    ws.onmessage = ({ data }) => {
      const e = JSON.parse(data);
      switch (e.type) {
        case "config_error":
          setConfigError(e.message);
          break;
        case "ready":
          setConfig({
            model: e.model,
            limit: e.limit,
            tools: e.tools,
            notes: e.notes,
            deepseek: e.deepseek,
          });
          if (e.chats.length) {
            setChats(e.chats);
            setKey(e.chats[0].key);
            select(e.chats[0].turns.length - 1);
          }
          break;
        case "notes":
          setConfig((old) => old && { ...old, notes: e.notes });
          break;
        case "model":
        case "tool":
          update((t) => ({ ...t, steps: [...t.steps, e] }));
          break;
        case "response":
        case "result":
          setApproval(undefined);
          update((t) => ({
            ...t,
            steps: [
              ...t.steps.slice(0, -1),
              { ...t.steps.at(-1)!, output: e.output, ms: e.ms },
            ],
          }));
          break;
        case "approve":
          setApproval(e);
          break;
        case "done":
        case "error":
          if (e.notes) setConfig((old) => old && { ...old, notes: e.notes });
          setBusy(false);
          setApproval(undefined);
          update((t) => ({
            ...t,
            answer: e.answer,
            ms: e.ms,
            error: e.message,
          }));
          break;
      }
    };
    ws.onclose = () => {
      setBusy(false);
      setOffline(true);
      setApproval(undefined);
      update((t) => ({ ...t, error: "连接中断" }));
    };
    return () => ws.close();
  }, []);
  function open(chat: Chat) {
    if (!busy) {
      setKey(chat.key);
      select(Math.max(0, chat.turns.length - 1));
    }
  }
  function create() {
    if (busy) return;
    const c = chats.find((c) => !c.turns.length) ?? blank();
    if (!chats.includes(c)) setChats([c, ...chats]);
    open(c);
  }
  function remove(c: Chat) {
    if (busy || offline || !config) return;
    send({ type: "delete", key: c.key });
    const rest = chats.filter((x) => x !== c);
    if (!rest.length) rest.push(blank());
    setChats(rest);
    if (c.key === key) open(rest[0]);
  }
  return {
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
  };
}
