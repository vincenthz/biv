//! A conversation's state in parts (rows and checkpoints, see `biv::state`),
//! through their bytes: a chat restored from them answers as the chat that
//! made them, without processing the conversation again.
//! `state <gguf> [--cpu] [--batch] [-n tokens]`
use std::time::Instant;

use biv::{
    Error,
    batch::{self, BatchOptions},
    chat::{Chat, ChatOptions, Event},
    engine::Engine,
    model::Model,
    sampler::{Sampler, SamplerConfig},
    state::{self, Checkpoint, PREFIX, Rows, StateRecord},
    tokenizer::Tokenizer,
};

const SYSTEM: &str = "You are a terse assistant for a team of embedded systems engineers. \
Answer in at most three sentences. Prefer concrete numbers, part names and register \
names to general advice.";

/// Rows per record: a turn's rows are cut in several
const CHUNK: usize = 37;

/// Greedy answer to `user`
fn ask(chat: &mut Chat<'_>, user: &str) -> String {
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    let mut text = String::new();
    chat.send(
        user,
        &mut sampler,
        |ev| {
            if let Event::Answer(a) = ev {
                text.push_str(a)
            }
        },
        || false,
    )
    .unwrap();
    text
}

fn check(what: &str, a: &str, b: &str) -> bool {
    if a == b {
        println!("  {what}: same text");
        true
    } else {
        println!("  {what}: DIFFERENT\n    {a:?}\n    {b:?}");
        false
    }
}

/// A record through its bytes, as a file would hold it
fn through_bytes(header: Vec<u8>, data: &[u8]) -> StateRecord {
    let (h, d) = state::record_size(header[..PREFIX].try_into().unwrap()).unwrap();
    assert_eq!((h, d), (header.len(), data.len()));
    StateRecord::from_parts(&header, data.to_vec()).unwrap()
}

fn rows_back(r: Rows) -> Rows {
    match through_bytes(r.header(), r.data()) {
        StateRecord::Rows(r) => r,
        _ => panic!("rows"),
    }
}

fn checkpoint_back(c: Checkpoint) -> Checkpoint {
    match through_bytes(c.header(), c.data()) {
        StateRecord::Checkpoint(c) => c,
        _ => panic!("a checkpoint"),
    }
}

/// The rows `from..to` of `chat`, in records of `CHUNK` rows
fn rows(chat: &Chat<'_>, from: usize, to: usize) -> Vec<Rows> {
    (from..to)
        .step_by(CHUNK)
        .map(|a| rows_back(chat.state_rows(a, (a + CHUNK).min(to)).unwrap()))
        .collect()
}

fn ok(rows: &[Rows]) -> impl Iterator<Item = Result<Rows, Error>> + '_ {
    rows.iter().cloned().map(Ok)
}

fn run(engine: &dyn Engine, tok: &Tokenizer, max_tokens: usize) -> bool {
    let id = engine.state_id();
    println!("state id: {id:?}");
    if id.is_none() {
        return true;
    }
    let opts = ChatOptions {
        system: Some(SYSTEM.into()),
        thinking: false,
        max_tokens,
        context: 4096,
        ..Default::default()
    };
    let (q1, q2) = (
        "How do I measure the stack high-water mark?",
        "And on the RISC-V cores?",
    );
    let mut same = true;

    // the system prompt, then a turn, kept in parts as they come
    let mut saver = Chat::new(engine, tok, opts.clone()).unwrap();
    saver.save().unwrap();
    let n_sys = saver.n_past();
    assert_eq!(saver.opening_tokens().unwrap().len(), n_sys);
    let t = Instant::now();
    let prefix_rows = rows(&saver, 0, n_sys);
    let prefix_cp = checkpoint_back(saver.checkpoint().unwrap());
    let bytes: usize = prefix_rows.iter().map(Rows::bytes).sum();
    println!(
        "system prompt: {n_sys} tokens, rows {} KB, checkpoint {} KB, in {:.3}s",
        bytes >> 10,
        prefix_cp.bytes() >> 10,
        t.elapsed().as_secs_f64()
    );
    let a1 = ask(&mut saver, q1);
    let n1 = saver.n_past();
    let turn_rows = rows(&saver, n_sys, n1);
    let turn_cp = checkpoint_back(saver.checkpoint().unwrap());
    let transcript = saver.transcript();
    let a2 = ask(&mut saver, q2);

    // the whole conversation read back
    let mut all = prefix_rows.clone();
    all.extend(turn_rows.iter().cloned());
    let mut back = Chat::new(engine, tok, opts.clone()).unwrap();
    let t = Instant::now();
    back.restore_state(&transcript, ok(&all), turn_cp.clone())
        .unwrap();
    println!(
        "restored {n1} tokens from their state in {:.3}s",
        t.elapsed().as_secs_f64()
    );
    assert_eq!(back.transcript(), transcript);
    same &= check("second turn, restored", &a2, &ask(&mut back, q2));

    // through the system prompt's own state: an empty conversation
    let opening = biv::transcript::Transcript {
        tokens: saver.opening_tokens().unwrap(),
        pending: 0,
        generated: Vec::new(),
    };
    back.restore_state(&opening, ok(&prefix_rows), prefix_cp.clone())
        .unwrap();
    same &= check(
        "first turn, from the system prompt's state",
        &a1,
        &ask(&mut back, q1),
    );

    // without the system prompt's rows: they are processed
    back.restore_state(&transcript, ok(&turn_rows), turn_cp.clone())
        .unwrap();
    same &= check(
        "second turn, the system prompt processed",
        &a2,
        &ask(&mut back, q2),
    );

    // an older checkpoint: the tokens after it are processed
    back.restore_state(&transcript, ok(&all), prefix_cp.clone())
        .unwrap();
    assert_eq!(back.transcript(), transcript);
    let older = ask(&mut back, q2);
    println!(
        "  second turn, from the system prompt's checkpoint: {}",
        if older == a2 {
            "same text"
        } else {
            "other text (other passes, other rounding)"
        }
    );

    // refused, and the chat left empty
    // (at once: nothing changes; as the rows come: the chat is empty)
    let refuse = |back: &mut Chat<'_>,
                  what: &str,
                  t: &biv::transcript::Transcript,
                  rows: &[Rows],
                  cp: &Checkpoint| {
        let before = back.n_past();
        match back.restore_state(t, ok(rows), cp.clone()) {
            Err(e) => println!("  {what}: refused, {e}"),
            Ok(()) => println!("  {what}: RESTORED"),
        }
        assert!(back.n_past() == before || back.n_past() == 0);
    };
    let mut other = transcript.clone();
    other.tokens[n_sys + 2] ^= 1;
    refuse(&mut back, "other tokens", &other, &all, &turn_cp);
    let gap: Vec<Rows> = all
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 2)
        .map(|(_, r)| r.clone())
        .collect();
    refuse(&mut back, "rows missing", &transcript, &gap, &turn_cp);
    refuse(
        &mut back,
        "rows short of the checkpoint",
        &transcript,
        &all[..all.len() - 1],
        &turn_cp,
    );
    let mut bad = turn_cp.header();
    let at = 38 + 3;
    bad[at] ^= 1;
    if let StateRecord::Checkpoint(c) =
        StateRecord::from_parts(&bad, turn_cp.data().to_vec()).unwrap()
    {
        refuse(&mut back, "another state id", &transcript, &all, &c);
    }

    // a session that doesn't draft takes a drafting one's state
    let mut no_draft = Chat::new(
        engine,
        tok,
        ChatOptions {
            draft: Some(0),
            ..opts.clone()
        },
    )
    .unwrap();
    no_draft
        .restore_state(&transcript, ok(&all), turn_cp.clone())
        .unwrap();
    same &= check(
        "second turn, restored without drafts",
        &a2,
        &ask(&mut no_draft, q2),
    );
    same
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let cpu = args.iter().any(|a| a == "--cpu");
    let batched = args.iter().any(|a| a == "--batch");
    args.retain(|a| a != "--cpu" && a != "--batch");
    let max_tokens = args
        .iter()
        .position(|a| a == "-n")
        .map(|i| args[i + 1].parse().unwrap())
        .unwrap_or(40);
    let path = args
        .first()
        .expect("usage: state <gguf> [--cpu] [--batch] [-n tokens]");

    let g = biv_cli::open_gguf(path).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let model = Model::load(&g).unwrap();
    let gpu = if cpu {
        None
    } else {
        biv_cli::gpu_engine(&model, 256).unwrap()
    };
    let engine: &dyn Engine = match &gpu {
        Some(g) => g.as_ref(),
        None => &model,
    };
    println!(
        "{}, fingerprint {:016x}",
        engine.description(),
        model.fingerprint()
    );
    let same = if batched {
        batch::serve(engine, &BatchOptions::default(), |h| {
            run(&h, &tok, max_tokens)
        })
        .unwrap()
    } else {
        run(engine, &tok, max_tokens)
    };
    println!("{}", if same { "ALL SAME" } else { "SOME DIFFERENT" });
}
