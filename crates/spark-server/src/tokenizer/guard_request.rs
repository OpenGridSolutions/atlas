// SPDX-License-Identifier: AGPL-3.0-only

//! Which parts of a chat request are data, and their marking before the
//! template renders them ([`super::data_guard`]).
//!
//! Data is every string a client or a tool can fill with arbitrary text:
//! message content (plain or as text parts), reasoning, names, tool-call
//! names and arguments, and everything inside the tool definitions (keys
//! included: tool schemas come from third parties). Roles, part types and
//! media references are structure and stay as they are.

use serde_json::{Map, Value};

use super::data_guard::DataGuard;

/// Marks every string and key under `value`.
pub(super) fn mark_tree(guard: &DataGuard, value: &mut Value) {
    match value {
        Value::String(s) => *s = guard.mark_text(s),
        Value::Array(items) => items.iter_mut().for_each(|v| mark_tree(guard, v)),
        Value::Object(map) => {
            let entries: Map<String, Value> = std::mem::take(map)
                .into_iter()
                .map(|(key, mut v)| {
                    mark_tree(guard, &mut v);
                    (guard.mark_text(&key), v)
                })
                .collect();
            *map = entries;
        }
        _ => {}
    }
}

/// Marks message text: a string, or the `text` of text parts. Media parts
/// are left alone.
fn mark_text_field(guard: &DataGuard, value: &mut Value) {
    match value {
        Value::String(s) => *s = guard.mark_text(s),
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(s) => *s = guard.mark_text(s),
                    Value::Object(map) => {
                        let is_text = map
                            .get("type")
                            .and_then(Value::as_str)
                            .is_none_or(|t| t == "text");
                        if let (true, Some(Value::String(s))) = (is_text, map.get_mut("text")) {
                            *s = guard.mark_text(s);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
}

/// An assistant message whose content starts with an inline reasoning
/// block (`<think>…</think>answer`, the way models print it) and that has no
/// reasoning field: the block moves to `reasoning_content`. Templates do
/// this split themselves on the raw text; it has to happen before the
/// content is marked as data, and only for this unambiguous form.
fn split_inline_reasoning(message: &mut Map<String, Value>) {
    if message.get("role").and_then(Value::as_str) != Some("assistant")
        || message.contains_key("reasoning_content")
        || message.contains_key("reasoning")
    {
        return;
    }
    let Some(content) = message.get("content").and_then(Value::as_str) else {
        return;
    };
    let Some(rest) = content.trim_start().strip_prefix("<think>") else {
        return;
    };
    let Some((reasoning, answer)) = rest.split_once("</think>") else {
        return;
    };
    let (reasoning, answer) = (
        reasoning.trim_matches('\n').to_string(),
        answer.trim_start_matches('\n').to_string(),
    );
    message.insert("reasoning_content".to_string(), Value::String(reasoning));
    message.insert("content".to_string(), Value::String(answer));
}

/// The messages as the template gets them.
///
/// `trusted_system_prefix`: text the server itself put at the start of the
/// first message's content (the tool-call instructions of the model's
/// parser, which spell control tokens on purpose). It keeps its control
/// tokens; only the text after it is data. Without a first message that
/// starts with exactly this text, everything is data.
pub(super) fn guard_messages(
    guard: &DataGuard,
    messages: &[Value],
    trusted_system_prefix: Option<&str>,
) -> Vec<Value> {
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| {
            let mut message = message.clone();
            let Some(map) = message.as_object_mut() else {
                return message;
            };
            if let (0, Some(prefix)) = (index, trusted_system_prefix) {
                match map.get_mut("content") {
                    Some(Value::String(content)) if content.starts_with(prefix) => {
                        let rest = guard.mark_text(&content[prefix.len()..]);
                        *content = format!("{prefix}{rest}");
                        return message;
                    }
                    _ => tracing::warn!(
                        "the first message does not start with the server's tool instructions; \
                         they are tokenized as data"
                    ),
                }
            }
            split_inline_reasoning(map);
            for field in ["content", "reasoning_content", "reasoning"] {
                if let Some(value) = map.get_mut(field) {
                    mark_text_field(guard, value);
                }
            }
            for field in ["name", "tool_call_id"] {
                if let Some(Value::String(s)) = map.get_mut(field) {
                    *s = guard.mark_text(s);
                }
            }
            if let Some(Value::Array(calls)) = map.get_mut("tool_calls") {
                for call in calls {
                    // OpenAI shape (`function: {name, arguments}`) and the
                    // flat shape some templates accept.
                    let target = match call.get_mut("function") {
                        Some(function) if function.is_object() => function,
                        _ => call,
                    };
                    if let Some(Value::String(name)) = target.get_mut("name") {
                        *name = guard.mark_text(name);
                    }
                    if let Some(arguments) = target.get_mut("arguments") {
                        mark_tree(guard, arguments);
                    }
                }
            }
            message
        })
        .collect()
}

/// The tool definitions as the template gets them.
pub(super) fn guard_tools(guard: &DataGuard, tools: &[Value]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut tool = tool.clone();
            mark_tree(guard, &mut tool);
            tool
        })
        .collect()
}
