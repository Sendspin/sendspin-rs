// ABOUTME: Example of a controller-only client (no audio playback)
// ABOUTME: Connects, sends playback commands, listens for server state updates

use clap::Parser;
use sendspin::protocol::messages::{GoodbyeReason, Message, RepeatMode};
use sendspin::{MemoryStore, ProtocolClientBuilder};
use std::io::BufRead;

/// Sendspin controller-only client
#[derive(Parser, Debug)]
#[command(name = "controller_only")]
struct Args {
    /// WebSocket URL of the Sendspin server
    #[arg(short, long, default_value = "ws://192.168.200.8:8927/sendspin")]
    server: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();

    let args = Args::parse();

    println!("Connecting to {}...", args.server);
    let builder = ProtocolClientBuilder::builder()
        .persistence(std::sync::Arc::new(MemoryStore::new()))
        .unpaired_access(true)
        .name("Controller Example".to_string())
        .controller()
        .build();

    let client = builder.connect(&args.server).await?;
    println!("Connected!");

    let conn = client.split();
    let controller = conn.controller;
    // This example consumes controller/general data only; drop role streams to avoid unread buffers.
    drop(conn.player);
    drop(conn.artwork);
    drop(conn.visualizer);
    let mut message_rx = conn.messages;
    let mut applied = conn.server_state;
    let state = applied.borrow_and_update().controller.clone();
    println!("[STATE/APPLIED] {state:?}");
    let guard = conn.guard;
    let mut state_open = true;
    let mut messages_open = true;

    println!("Commands: play, pause, stop, next, prev, vol <0-100>, mute, unmute,");
    println!("          repeat <off|one|all>, shuffle, unshuffle, switch, quit");

    let (line_tx, mut lines) = tokio::sync::mpsc::channel(8);
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            if line_tx.blocking_send(line).is_err() {
                break;
            }
        }
    });

    loop {
        tokio::select! {
            changed = applied.changed(), if state_open => match changed {
                Ok(()) => {
                    let state = applied.borrow_and_update().controller.clone();
                    println!("[STATE/APPLIED] {state:?}");
                }
                Err(_) => state_open = false,
            },
            message = message_rx.recv(), if messages_open => match message {
                Some(Message::ServerState(_)) => {}
                Some(other) => println!("[MSG] {other:?}"),
                None => messages_open = false,
            },
            line = lines.recv() => {
                let line = match line {
                    Some(l) => l?,
                    None => break,
                };
                let parts: Vec<&str> = line.split_whitespace().collect();
                match parts.first().copied() {
                    Some("play") => controller.play().await?,
                    Some("pause") => controller.pause().await?,
                    Some("stop") => controller.stop().await?,
                    Some("next") => controller.next().await?,
                    Some("prev") => controller.previous().await?,
                    Some("vol") => {
                        if let Some(v) = parts.get(1).and_then(|s| s.parse::<u8>().ok()) {
                            controller.set_volume(v).await?;
                        } else {
                            println!("Usage: vol <0-100>");
                            continue;
                        }
                    }
                    Some("mute") => controller.set_mute(true).await?,
                    Some("unmute") => controller.set_mute(false).await?,
                    Some("repeat") => match parts.get(1).copied() {
                        Some("off") => controller.repeat(RepeatMode::Off).await?,
                        Some("one") => controller.repeat(RepeatMode::One).await?,
                        Some("all") => controller.repeat(RepeatMode::All).await?,
                        _ => { println!("Usage: repeat <off|one|all>"); continue; }
                    }
                    Some("shuffle") => controller.shuffle(true).await?,
                    Some("unshuffle") => controller.shuffle(false).await?,
                    Some("switch") => controller.switch().await?,
                    Some("quit") => break,
                    _ => { println!("Unknown command"); continue; }
                }
                println!("[SENT] {}", line);
            }
        }
        if !state_open && !messages_open {
            println!("Connection closed");
            break;
        }
    }

    if state_open || messages_open {
        guard.disconnect(GoodbyeReason::Shutdown).await?;
    }

    Ok(())
}
