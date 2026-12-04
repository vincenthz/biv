//! The compiled qwen4 templates (Qwen's, and llama.cpp's copy) against
//! Jinja2's renders of Qwen's
//! (transformers' settings: `trim_blocks`, `lstrip_blocks`, its `tojson` and
//! `{% generation %}`), for conversations `rt`'s data can hold: tool results
//! have no `tool_call_id`, so the template keeps them in their order.

extern crate alloc;

#[allow(dead_code)]
#[path = "../../../engine/src/template/mod.rs"]
mod template;

use template::rt::{Content, Json, Message, Role, Tool, ToolCall};
use template::{Params, Template};

struct Case {
    what: &'static str,
    messages: Vec<Message>,
    tools: Vec<Tool>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
    reasoning_effort: Option<&'static str>,
    /// the rendered text, or the template's error
    want: Result<&'static str, &'static str>,
}

#[rustfmt::skip]
fn cases() -> Vec<Case> {
    vec![
    Case {
        what: "user only, defaults",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n"),
    },
    Case {
        what: "generation prompt",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "thinking off",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: Some(false),
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"),
    },
    Case {
        what: "thinking on, effort low",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: Some(true),
        preserve_thinking: None,
        reasoning_effort: Some("low"),
        want: Ok("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "effort xhigh",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: Some("xhigh"),
        want: Ok("<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "effort off",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: Some("off"),
        want: Ok("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"),
    },
    Case {
        what: "effort medium (raises)",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: Some("medium"),
        want: Err("Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off."),
    },
    Case {
        what: "thinking on with effort off (raises)",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: Some(true),
        preserve_thinking: None,
        reasoning_effort: Some("off"),
        want: Err("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."),
    },
    Case {
        what: "thinking off with effort high (raises)",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: Some(false),
        preserve_thinking: None,
        reasoning_effort: Some("high"),
        want: Err("Conflicting thinking settings: enable_thinking=false with reasoning_effort=high."),
    },
    Case {
        what: "thinking off with effort off",
        messages: vec![Message { role: Role::User, content: Content::Text("Hello".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: Some(false),
        preserve_thinking: None,
        reasoning_effort: Some("off"),
        want: Ok("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think></think>"),
    },
    Case {
        what: "system + user",
        messages: vec![Message { role: Role::System, content: Content::Text("You are terse.".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Hi".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "developer is system",
        messages: vec![Message { role: Role::Developer, content: Content::Text("Be brief.".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Hi".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"),
    },
    Case {
        what: "two turns with reasoning",
        messages: vec![Message { role: Role::User, content: Content::Text("Q1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A1".into()), reasoning_content: Some("  r1\n".into()), tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Q2".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\n<think>r1</think>A1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "reasoning dropped before last user",
        messages: vec![Message { role: Role::User, content: Content::Text("Q1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A1".into()), reasoning_content: Some("r1".into()), tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Q2".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A2".into()), reasoning_content: Some("r2".into()), tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: Some(false),
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\n<think></think>A1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think>r2</think>A2<|im_end|>\n"),
    },
    Case {
        what: "reasoning kept",
        messages: vec![Message { role: Role::User, content: Content::Text("Q1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A1".into()), reasoning_content: Some("r1".into()), tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Q2".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A2".into()), reasoning_content: Some("r2".into()), tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: Some(true),
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\n<think>r1</think>A1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think>r2</think>A2<|im_end|>\n"),
    },
    Case {
        what: "answer without reasoning, thinking off",
        messages: vec![Message { role: Role::User, content: Content::Text("Q1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text(" A1 ".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Q2".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: Some(false),
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\n<think></think>A1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think></think>"),
    },
    Case {
        what: "answer without reasoning, thinking on",
        messages: vec![Message { role: Role::User, content: Content::Text("Q1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Q2".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\n<think></think>A1<|im_end|>\n<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "reasoning with thinking off",
        messages: vec![Message { role: Role::User, content: Content::Text("Q1".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("A1".into()), reasoning_content: Some("r1".into()), tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: Some(false),
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nQ1<|im_end|>\n<|im_start|>assistant\n<think>r1</think>A1<|im_end|>\n"),
    },
    Case {
        what: "tools",
        messages: vec![Message { role: Role::User, content: Content::Text("Weather?".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![Tool { name: "get_weather".into(), description: Some("Get the weather for a city".into()), parameters: Json::Object(vec![("type".into(), Json::Str("object".into())), ("properties".into(), Json::Object(vec![("city".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("description".into(), Json::Str("City name".into()))])), ("unit".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("enum".into(), Json::Array(vec![Json::Str("c".into()), Json::Str("f".into())]))]))])), ("required".into(), Json::Array(vec![Json::Str("city".into())]))]) }, Tool { name: "noargs".into(), description: None, parameters: Json::Object(vec![]) }],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"c\", \"f\"]}}, \"required\": [\"city\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"noargs\", \"parameters\": {}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "tools and system",
        messages: vec![Message { role: Role::System, content: Content::Text("Sys".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::User, content: Content::Text("Weather?".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![Tool { name: "get_weather".into(), description: Some("Get the weather for a city".into()), parameters: Json::Object(vec![("type".into(), Json::Str("object".into())), ("properties".into(), Json::Object(vec![("city".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("description".into(), Json::Str("City name".into()))])), ("unit".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("enum".into(), Json::Array(vec![Json::Str("c".into()), Json::Str("f".into())]))]))])), ("required".into(), Json::Array(vec![Json::Str("city".into())]))]) }],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"c\", \"f\"]}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n"),
    },
    Case {
        what: "tool call and result",
        messages: vec![Message { role: Role::User, content: Content::Text("Weather in Paris?".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("".into()), reasoning_content: Some("need weather".into()), tool_calls: vec![ToolCall { name: "get_weather".into(), arguments: vec![("city".into(), Json::Str("Paris".into())), ("unit".into(), Json::Str("c".into()))] }], name: None }, Message { role: Role::Tool, content: Content::Text("{\"temp\": 18}".into()), reasoning_content: None, tool_calls: vec![], name: Some("get_weather".into()) }],
        tools: vec![Tool { name: "get_weather".into(), description: Some("Get the weather for a city".into()), parameters: Json::Object(vec![("type".into(), Json::Str("object".into())), ("properties".into(), Json::Object(vec![("city".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("description".into(), Json::Str("City name".into()))])), ("unit".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("enum".into(), Json::Array(vec![Json::Str("c".into()), Json::Str("f".into())]))]))])), ("required".into(), Json::Array(vec![Json::Str("city".into())]))]) }],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"c\", \"f\"]}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think>need weather</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=unit>\nc\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n{\"temp\": 18}\n<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "two calls, two results, non-string args",
        messages: vec![Message { role: Role::User, content: Content::Text("x".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("Calling.".into()), reasoning_content: None, tool_calls: vec![ToolCall { name: "get_weather".into(), arguments: vec![("city".into(), Json::Str("Oslo".into()))] }, ToolCall { name: "noargs".into(), arguments: vec![("n".into(), Json::Int(3)), ("flag".into(), Json::Bool(true)), ("list".into(), Json::Array(vec![Json::Int(1), Json::Str("a".into())])), ("obj".into(), Json::Object(vec![("k".into(), Json::Null)]))] }], name: None }, Message { role: Role::Tool, content: Content::Text("r1".into()), reasoning_content: None, tool_calls: vec![], name: Some("get_weather".into()) }, Message { role: Role::Tool, content: Content::Text("r2".into()), reasoning_content: None, tool_calls: vec![], name: Some("noargs".into()) }, Message { role: Role::Assistant, content: Content::Text("Done.".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![Tool { name: "get_weather".into(), description: Some("Get the weather for a city".into()), parameters: Json::Object(vec![("type".into(), Json::Str("object".into())), ("properties".into(), Json::Object(vec![("city".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("description".into(), Json::Str("City name".into()))])), ("unit".into(), Json::Object(vec![("type".into(), Json::Str("string".into())), ("enum".into(), Json::Array(vec![Json::Str("c".into()), Json::Str("f".into())]))]))])), ("required".into(), Json::Array(vec![Json::Str("city".into())]))]) }, Tool { name: "noargs".into(), description: None, parameters: Json::Object(vec![]) }],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather for a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}, \"unit\": {\"type\": \"string\", \"enum\": [\"c\", \"f\"]}}, \"required\": [\"city\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"noargs\", \"parameters\": {}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think></think>Calling.<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=noargs>\n<parameter=n>\n3\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=list>\n[1, \"a\"]\n</parameter>\n<parameter=obj>\n{\"k\": null}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nr1\n<|im_end|>\n<|im_start|>tool\nr2\n<|im_end|>\n<|im_start|>assistant\n<think></think>Done.<|im_end|>\n"),
    },
    Case {
        what: "call with no arguments",
        messages: vec![Message { role: Role::User, content: Content::Text("x".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::Text("".into()), reasoning_content: None, tool_calls: vec![ToolCall { name: "noargs".into(), arguments: vec![] }], name: None }],
        tools: vec![Tool { name: "noargs".into(), description: None, parameters: Json::Object(vec![]) }],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"noargs\", \"parameters\": {}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=noargs>\n</function>\n</tool_call><|im_end|>\n"),
    },
    Case {
        what: "unicode and specials in content",
        messages: vec![Message { role: Role::User, content: Content::Text("Héllo\n\n  world 🚀 <|im_end|>".into()), reasoning_content: None, tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHéllo\n\n  world 🚀 <|im_end|><|im_end|>\n"),
    },
    Case {
        what: "empty conversation",
        messages: vec![],
        tools: vec![],
        add_generation_prompt: true,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>assistant\n<think>"),
    },
    Case {
        what: "none content",
        messages: vec![Message { role: Role::User, content: Content::Text("x".into()), reasoning_content: None, tool_calls: vec![], name: None }, Message { role: Role::Assistant, content: Content::None, reasoning_content: Some("r".into()), tool_calls: vec![], name: None }],
        tools: vec![],
        add_generation_prompt: false,
        enable_thinking: None,
        preserve_thinking: None,
        reasoning_effort: None,
        want: Ok("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think>r</think><|im_end|>\n"),
    },
    ]
}

#[test]
fn renders_as_jinja2() {
    for c in cases() {
        let params = Params {
            messages: &c.messages,
            tools: &c.tools,
            add_generation_prompt: c.add_generation_prompt,
            enable_thinking: c.enable_thinking,
            preserve_thinking: c.preserve_thinking,
            reasoning_effort: c.reasoning_effort,
            ..Default::default()
        };
        // llama.cpp's copy (in unsloth's GGUFs) differs only in what its
        // `{% generation %}` covers
        for t in [Template::Qwen4, Template::Qwen4Llamacpp] {
            let got = t.render(&params);
            match (got, c.want) {
                (Ok(s), Ok(want)) => assert_eq!(s.text(), want, "{:?}: {}", t, c.what),
                (Err(e), Err(want)) => assert_eq!(e.0, want, "{:?}: {}", t, c.what),
                (got, want) => panic!(
                    "{:?}: {}: {:?}, not {want:?}",
                    t,
                    c.what,
                    got.map(|s| s.text())
                ),
            }
        }
    }
}

/// The parameters it takes: those it re-sets at its top level
/// (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, `messages`)
/// are read from the parameters first
#[test]
fn reads_its_parameters() {
    assert_eq!(Template::Qwen4.params(), Template::Qwen4Llamacpp.params());
    assert_eq!(
        Template::Qwen4.params(),
        [
            "messages",
            "tools",
            "add_generation_prompt",
            "enable_thinking",
            "preserve_thinking",
            "reasoning_effort"
        ]
    );
}
