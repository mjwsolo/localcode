/**
 * The channel from LocalCode's server plugin to its terminal UI entry. The server
 * side has no screen; notifications (a stopped task, a crashed model server, an
 * output limit) are emitted as RPC events that `tui.ts` shows as toasts.
 */
export const Definition = {
  id: "localcode",
  methods: {
    // The window's answer to a `control` event.
    controlResult: {
      input: {
        type: "object",
        properties: { id: { type: "string" }, ok: { type: "boolean" }, message: { type: "string" } },
        required: ["id", "ok", "message"],
      },
      output: { type: "object", properties: {} },
    },
  },
  events: {
    // The `localcode` tool asks the window showing this session to act (see control.ts).
    control: {
      schema: {
        type: "object",
        properties: {
          id: { type: "string" },
          sessionID: { type: "string" },
          open: { type: "string" },
          thinking: { type: "string" },
          info: { type: "boolean" },
          model: { type: "object" },
        },
        required: ["id", "sessionID"],
      },
    },
    toast: {
      schema: {
        type: "object",
        properties: {
          title: { type: "string" },
          message: { type: "string" },
          variant: { type: "string", enum: ["info", "success", "warning", "error"] },
          duration: { type: "number" },
        },
        required: ["message", "variant"],
      },
    },
  },
} as const;

export type Toast = { title?: string; message: string; variant: "info" | "success" | "warning" | "error"; duration?: number };

export * as LocalcodeRpc from "./rpc";
