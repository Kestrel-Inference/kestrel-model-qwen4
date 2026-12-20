// SPDX-License-Identifier: Apache-2.0

//! Qwen4 streaming output parser implementing the Model Package ABI v1.0
//! output-parser contract.
//!
//! The parser mirrors the legacy serve stream pipeline: incremental decoding
//! with stop-token/stop-string handling, `<think>` reasoning splitting, and
//! the Qwen4 streaming tool-call detector. Unary responses push all tokens in
//! one call and aggregate the ordered events.

use std::sync::Arc;

use kestrel_chat::output_decoder::OutputDecoder;
use kestrel_chat::reasoning::ReasoningStream;
use kestrel_chat::tokenizer::TokenizerWrapper;
use kestrel_model_protocol::{OutputEvent, OutputParser, ParserMode, ParserOutput, ProtocolError};
use serde_json::Value;

use super::response::{DetectedCalls, Qwen4StreamDetector};

pub(crate) struct Qwen4OutputParser {
    decoder: OutputDecoder,
    reasoning: Option<ReasoningStream>,
    detector: Option<Qwen4StreamDetector>,
    mode: ParserMode,
    tool_call_count: usize,
    has_tool_calls: bool,
    finished: bool,
}

impl Qwen4OutputParser {
    pub(crate) fn new(
        tokenizer: Arc<TokenizerWrapper>,
        mode: ParserMode,
        open_thinking: bool,
        tools: Vec<Value>,
        stop_token_ids: Vec<u32>,
        stop_strings: Vec<String>,
    ) -> Self {
        let reasoning =
            (mode == ParserMode::Chat).then(|| ReasoningStream::new(true, open_thinking));
        let detector = (mode == ParserMode::Chat).then(|| Qwen4StreamDetector::new(tools));
        Self {
            decoder: OutputDecoder::new(tokenizer, stop_token_ids, stop_strings),
            reasoning,
            detector,
            mode,
            tool_call_count: 0,
            has_tool_calls: false,
            finished: false,
        }
    }

    fn emit_update(
        &mut self,
        events: &mut Vec<OutputEvent>,
        delta: Option<String>,
        final_flush: bool,
    ) -> Result<(), ProtocolError> {
        let content_delta = if let Some(reasoning) = self.reasoning.as_mut() {
            let (reasoning_delta, content_delta) =
                reasoning.update(self.decoder.confirmed(), final_flush);
            if let Some(text) = reasoning_delta
                && !text.is_empty()
            {
                events.push(OutputEvent::Reasoning { text });
            }
            content_delta
        } else {
            delta
        };
        if let Some(text) = content_delta
            && !text.is_empty()
        {
            self.feed_content_delta(events, &text)?;
        }
        if final_flush && self.mode == ParserMode::Chat {
            self.finish_tool_stream(events)?;
        }
        Ok(())
    }

    fn feed_content_delta(
        &mut self,
        events: &mut Vec<OutputEvent>,
        delta: &str,
    ) -> Result<(), ProtocolError> {
        let result = self
            .detector
            .as_mut()
            .map(|detector| detector.parse_increment(delta));
        match result {
            Some(Ok(parsed)) => self.emit_detected(events, parsed),
            Some(Err(error)) => Err(error.into()),
            None => {
                events.push(OutputEvent::Content {
                    text: delta.to_string(),
                });
                Ok(())
            }
        }
    }

    fn finish_tool_stream(&mut self, events: &mut Vec<OutputEvent>) -> Result<(), ProtocolError> {
        let result = self.detector.as_mut().map(|detector| detector.finish());
        match result {
            Some(Ok(parsed)) => self.emit_detected(events, parsed),
            Some(Err(error)) => Err(error.into()),
            None => Ok(()),
        }
    }

    fn emit_detected(
        &mut self,
        events: &mut Vec<OutputEvent>,
        parsed: DetectedCalls,
    ) -> Result<(), ProtocolError> {
        if !parsed.normal_text.is_empty() {
            events.push(OutputEvent::Content {
                text: parsed.normal_text,
            });
        }
        if parsed.calls.is_empty() {
            return Ok(());
        }
        self.has_tool_calls = true;
        let mut deltas = Vec::with_capacity(parsed.calls.len());
        for call in parsed.calls {
            let index = self.tool_call_count;
            self.tool_call_count += 1;
            let index_u32 = u32::try_from(index)
                .map_err(|_| ProtocolError::internal("tool call index overflow"))?;
            deltas.push(call.into_delta(index_u32));
        }
        events.push(OutputEvent::ToolCalls { calls: deltas });
        Ok(())
    }
}

impl OutputParser for Qwen4OutputParser {
    fn push(&mut self, tokens: &[u32], final_flush: bool) -> Result<ParserOutput, ProtocolError> {
        let mut events = Vec::new();
        if self.finished {
            return Ok(ParserOutput {
                events,
                stopped: self.decoder.stopped(),
                has_tool_calls: self.has_tool_calls,
            });
        }
        for &token in tokens {
            if self.decoder.stopped() {
                break;
            }
            let delta = self
                .decoder
                .push_token(token)
                .map_err(ProtocolError::from)?;
            let stopped_now = self.decoder.stopped();
            self.emit_update(&mut events, delta, stopped_now)?;
            if stopped_now {
                self.finished = true;
                break;
            }
        }
        if final_flush && !self.finished {
            let delta = self.decoder.finish().map_err(ProtocolError::from)?;
            self.emit_update(&mut events, delta, true)?;
            self.finished = true;
        }
        Ok(ParserOutput {
            events,
            stopped: self.decoder.stopped(),
            has_tool_calls: self.has_tool_calls,
        })
    }
}

#[cfg(test)]
mod tests;
