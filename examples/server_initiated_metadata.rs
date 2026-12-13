// ABOUTME: Inbound listener that announces the metadata role via mDNS and
// ABOUTME: lets ConnectionManager handle spec multi-server arbitration
// ABOUTME: Only partly spec-compliant: a real client would also persist the last-played server across restarts

use clap::Parser;
use mdns_sd::{ServiceDaemon, ServiceInfo};
use sendspin::protocol::manager::ConnectionManager;
use sendspin::protocol::messages::{Message, PlaybackState};
use sendspin::{FileStore, ProtocolClientBuilder};
use std::sync::Arc;

/// Sendspin metadata client using the managed inbound listener
#[derive(Parser, Debug)]
#[command(name = "server_initiated_metadata")]
struct Args {
    /// Address to bind the listener on (8928 is the recommended client port)
    #[arg(short, long, default_value = "0.0.0.0:8928")]
    bind: String,

    /// Friendly name advertised in the mDNS TXT record
    #[arg(short, long, default_value = "Metadata Listener")]
    name: String,

    /// Directory that keeps the client's identity key across restarts
    #[arg(short, long, default_value = "sendspin-metadata-data")]
    data_dir: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();

    let args = Args::parse();
    let listener = ProtocolClientBuilder::builder()
        .persistence(Arc::new(FileStore::new(&args.data_dir)))
        .unpaired_access(true)
        .name(args.name.clone())
        .metadata()
        .build()
        .listen(&args.bind)
        .await?;

    let port = listener.local_addr()?.port();

    // The manager owns the accept loop from here: concurrent inbound
    // handshakes, the spec keep-or-switch policy (playback beats idle,
    // last-played breaks idle ties), and goodbye(another_server) to
    // every losing connection.
    let mut manager = ConnectionManager::new(listener);

    // Advertise _sendspin._tcp.local. so servers can discover and dial in.
    let daemon = ServiceDaemon::new()?;
    let service = ServiceInfo::new(
        "_sendspin._tcp.local.",
        &args.name,
        "sendspin-metadata-listener.local.",
        "",
        port,
        &[("path", "/sendspin"), ("name", args.name.as_str())][..],
    )?
    .enable_addr_auto();
    daemon.register(service)?;

    println!("Listening on :{port}, advertising _sendspin._tcp.local. — waiting for server...");

    // Each iteration serves one arbitration winner. When the manager
    // switches servers (or the server goes away), the connection's channels
    // close, the inner loop ends, and next_connection() yields the
    // replacement.
    while let Some(mut conn) = manager.next_connection().await {
        let peer = conn.peer;
        let server_id = conn.server_id.clone();
        println!(
            "[{peer}] now serving server_id={server_id} activities={:?}",
            conn.activation.activities
        );

        // This client negotiates metadata only, so role stream receivers are not consumed.
        drop(conn.player);
        drop(conn.artwork);
        drop(conn.visualizer);
        let mut applied = conn.server_state;
        let metadata = applied.borrow_and_update().metadata.clone();
        println!("[{peer}] [METADATA/APPLIED] {metadata:?}");
        let mut state_open = true;
        let mut messages_open = true;
        while state_open || messages_open {
            tokio::select! {
                changed = applied.changed(), if state_open => match changed {
                    Ok(()) => {
                        let metadata = applied.borrow_and_update().metadata.clone();
                        println!("[{peer}] [METADATA/APPLIED] {metadata:?}");
                    }
                    Err(_) => state_open = false,
                },
                message = conn.messages.recv(), if messages_open => match message {
                    Some(Message::GroupUpdate(g)) if g.playback_state == Some(PlaybackState::Playing) => {
                        // Feed the policy input back so a returning server wins
                        // idle ties. A spec-compliant client would also
                        // persist this to disk here.
                        manager.set_last_played(Some(server_id.clone()));
                        println!("[{peer}] playing — recorded as last played");
                    }
                    Some(Message::ServerState(_)) => {}
                    Some(other) => println!("[{peer}] [MSG] {other:?}"),
                    None => messages_open = false,
                },
            }
        }
        println!("[{peer}] disconnected — waiting for next server...");
    }

    Ok(())
}
