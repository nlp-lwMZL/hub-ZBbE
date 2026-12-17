import Sender from "@ant-design/x/es/sender";
import { Dropdown } from "antd";
import { ArrowUp, ChevronDown, Square, Wrench } from "lucide-react";
import { toolInfo } from "./Trace";
import type { Config } from "./session";
interface Props {
  draft: string;
  setDraft: (value: string) => void;
  submit: (value: string) => void;
  busy: boolean;
  config?: Config;
  setInfo: (name: string) => void;
  stop: () => void;
}
export function Composer({
  draft,
  setDraft,
  submit,
  busy,
  config,
  setInfo,
  stop,
}: Props) {
  return (
    <Sender
      value={draft}
      onChange={setDraft}
      onKeyDown={(event) => {
        if (
          event.key === "Enter" &&
          !event.shiftKey &&
          !event.nativeEvent.isComposing &&
          event.keyCode !== 229
        ) {
          event.preventDefault();
          submit(draft);
          return false;
        }
      }}
      autoSize={{ minRows: 2, maxRows: 6 }}
      placeholder="输入消息，Enter 发送，Shift + Enter 换行"
      suffix={false}
      footer={() => (
        <div className="composeRow">
          <Dropdown
            placement="topLeft"
            trigger={["click"]}
            menu={{
              items: config?.tools.map((t) => ({
                key: t.name,
                label: toolInfo(t.name).title,
              })),
              onClick: (item) => setInfo(item.key),
            }}
          >
            <button className="toolBtn">
              <Wrench size={14} />
              工具 {config?.tools.length ?? 0}
              <ChevronDown size={13} />
            </button>
          </Dropdown>
          <span className="push counter">{draft.length} / 8000</span>
          <button
            aria-label={busy ? "停止运行" : "发送"}
            className="send"
            disabled={
              !busy && (!config || !draft.trim() || draft.length > 8000)
            }
            onClick={() => (busy ? stop() : submit(draft))}
          >
            {busy ? <Square size={15} fill="white" /> : <ArrowUp size={19} />}
          </button>
        </div>
      )}
    />
  );
}
