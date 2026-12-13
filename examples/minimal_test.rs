// ABOUTME: Minimal client that prints general non-role protocol messages
// ABOUTME: Role streams are intentionally dropped and not inspected

use clap::Parser;
use sendspin::protocol::messages::Message;
use sendspin::{MemoryStore, ProtocolClientBuilder};

/// Minimal Sendspin test client
#[derive(Parser, Debug)]
#[command(name = "minimal_test")]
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
    let test = ProtocolClientBuilder::builder()
        .persistence(std::sync::Arc::new(MemoryStore::new()))
        .unpaired_access(true)
        .name("Minimal Test Client".to_string())
        .metadata()
        .build();

    let client = test.connect(&args.server).await?;
    println!("Connected! Server said hello.");

    // Split client
    let conn = client.split();
    let mut message_rx = conn.messages;
    let mut applied = conn.server_state;
    let metadata = applied.borrow_and_update().metadata.clone();
    println!("[METADATA/APPLIED] {metadata:?}");
    let mut state_open = true;
    let mut messages_open = true;
    drop(conn.player);
    drop(conn.artwork);
    drop(conn.visualizer);
    let _guard = conn.guard;

    println!("\nListening for general protocol messages from server...\n");

    // Role stream events and audio are consumed by their own receivers, which this client drops.
    while state_open || messages_open {
        tokio::select! {
            changed = applied.changed(), if state_open => match changed {
                Ok(()) => {
                    let metadata = applied.borrow_and_update().metadata.clone();
                    println!("[METADATA/APPLIED] {metadata:?}");
                }
                Err(_) => state_open = false,
            },
            message = message_rx.recv(), if messages_open => match message {
                Some(Message::ServerState(_)) => {}
                Some(other) => println!("[TEXT MESSAGE] {other:?}"),
                None => messages_open = false,
            },
        }
    }
    println!("Connection closed");

    Ok(())
}
