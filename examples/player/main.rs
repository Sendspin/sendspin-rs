// ABOUTME: Minimal Sendspin player using the public player session API

use sendspin::audio::decode::{Decoder, StreamDecoder};
use sendspin::audio::{
    AudioBuffer, AudioFormat, CommitRejected, InstallRejected, PlayerEvent, PlayerSession,
    PlayerStatus, SyncedPlayer, SyncedPlayerConfig,
};
use sendspin::protocol::messages::{
    AudioFormatSpec, PlayerState, PlayerStateCommand, PlayerV1Support, StreamPlayerConfig,
};
use sendspin::sync::ClockSync;
use sendspin::{FileStore, ProtocolClientBuilder};
use std::error::Error;

type SharedClock = std::sync::Arc<parking_lot::Mutex<ClockSync>>;

/// Player controls the application owns across restarts.
///
/// The spec requires clients to persist `output_delay_ms` across reboots
/// and reconnects, and recommends persisting volume/mute. These live in the
/// application's own `controls.json`, not the library's persistence store —
/// that store only keeps the identity key that gives the client its
/// `client_id`.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct PersistedControls {
    output_delay_ms: u16,
    volume: u8,
    muted: bool,
}

impl Default for PersistedControls {
    fn default() -> Self {
        Self {
            output_delay_ms: 0,
            volume: 50,
            muted: false,
        }
    }
}

impl PersistedControls {
    fn load(dir: &std::path::Path) -> Self {
        std::fs::read_to_string(dir.join("controls.json"))
            .ok()
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default()
    }

    fn save(&self, dir: &std::path::Path) -> std::io::Result<()> {
        let json = serde_json::to_string(self).map_err(std::io::Error::other)?;
        std::fs::write(dir.join("controls.json"), json)
    }
}

fn install_output(
    session: &mut PlayerSession,
    format: &AudioFormat,
    clock_sync: &SharedClock,
    output: &mut Option<SyncedPlayer>,
) -> Result<(), Box<dyn Error>> {
    if let Err(error) = session.release_output() {
        log::warn!("Failed to clear the previous audio output: {error}");
    }
    drop(output.take());
    let player = SyncedPlayer::new(
        format.clone(),
        std::sync::Arc::clone(clock_sync),
        SyncedPlayerConfig::new(),
    )?;
    match session
        .begin_output_install()
        .and_then(|permit| permit.install(player.control()))
    {
        Ok(()) => *output = Some(player),
        // The next `recv` returns `None` and ends the loop.
        Err(InstallRejected::Closed) => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

async fn receive_audio(
    session: &mut PlayerSession,
    clock_sync: SharedClock,
    output: &mut Option<SyncedPlayer>,
) -> Result<(), Box<dyn Error>> {
    // The decoder follows each work's receipt-time epoch, not the latest
    // start: a format change never re-decodes held chunks with the new
    // configuration.
    let mut decoder: Option<(StreamDecoder, StreamPlayerConfig)> = None;
    let mut stream_format: Option<AudioFormat> = None;
    while let Some(event) = session.recv().await {
        match event {
            PlayerEvent::OutputLost(error) => {
                log::warn!("Audio output lost, reopening: {error}");
                drop(output.take());
                if let Some(format) = stream_format.as_ref() {
                    install_output(session, format, &clock_sync, output)?;
                }
            }
            PlayerEvent::Start(config) => {
                let state = StreamDecoder::new(&config)?;
                // Keep buffered audio playing when the new format fits the open device.
                let reusable = output.as_ref().is_some_and(|player| {
                    player.format().sample_rate == state.format().sample_rate
                        && player.format().channels == state.format().channels
                });
                if !reusable {
                    install_output(session, state.format(), &clock_sync, output)?;
                }
                stream_format = Some(state.format().clone());
            }
            PlayerEvent::Audio(work) => {
                let Some(format) = work.format() else {
                    continue;
                };
                if decoder.as_ref().is_none_or(|(_, epoch)| epoch != format) {
                    decoder = Some((StreamDecoder::new(format)?, format.clone()));
                }
                let (state, _) = decoder.as_ref().unwrap();
                let samples = state.decode(work.data())?;
                let buffer = AudioBuffer {
                    timestamp: work.timestamp(),
                    samples,
                    format: state.format().clone(),
                };
                // A failed device is reported as the next `OutputLost` event.
                if let Err(CommitRejected::Output(error)) = work.commit(buffer) {
                    log::warn!("Audio output rejected a buffer: {error}");
                }
            }
            // The library already clears the output queue before publishing this event.
            PlayerEvent::Clear => {}
            PlayerEvent::End => {
                session.release_output()?;
                drop(output.take());
                decoder = None;
                stream_format = None;
            }
        }
    }
    if *session.status().borrow() == PlayerStatus::Closed {
        Ok(())
    } else {
        Err("player event stream ended while still open".into())
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    env_logger::init();
    let server = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "ws://localhost:8927/sendspin".into());
    let name = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "Sendspin-RS Player".into());
    let data_dir = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "sendspin-player-data".into());
    let data_dir = std::path::PathBuf::from(data_dir);
    std::fs::create_dir_all(&data_dir)?;
    let controls = PersistedControls::load(&data_dir);
    let client = ProtocolClientBuilder::builder()
        .persistence(std::sync::Arc::new(FileStore::new(&data_dir)))
        .unpaired_access(true)
        .name(name)
        .player_v1_support(PlayerV1Support {
            supported_formats: vec![
                AudioFormatSpec {
                    codec: "pcm".into(),
                    channels: 2,
                    sample_rate: 48_000,
                    bit_depth: 16,
                },
                AudioFormatSpec {
                    codec: "pcm".into(),
                    channels: 2,
                    sample_rate: 48_000,
                    bit_depth: 24,
                },
                AudioFormatSpec {
                    codec: "opus".into(),
                    channels: 2,
                    sample_rate: 48_000,
                    bit_depth: 16,
                },
                AudioFormatSpec {
                    codec: "flac".into(),
                    channels: 2,
                    sample_rate: 48_000,
                    bit_depth: 16,
                },
                AudioFormatSpec {
                    codec: "flac".into(),
                    channels: 2,
                    sample_rate: 48_000,
                    bit_depth: 24,
                },
            ],
            buffer_capacity: 50 * 1024 * 1024,
            supported_commands: vec!["volume".into(), "mute".into()],
        })
        .initial_player_state(PlayerState {
            volume: Some(controls.volume),
            muted: Some(controls.muted),
            output_delay_ms: controls.output_delay_ms,
            required_lead_time_ms: 500,
            min_buffer_ms: 500,
            supported_commands: vec![
                PlayerStateCommand::Volume,
                PlayerStateCommand::Mute,
                PlayerStateCommand::SetOutputDelay,
            ],
            format: None,
        })
        .build()
        .connect(&server)
        .await?;
    let conn = client.split();
    drop(conn.artwork);
    drop(conn.visualizer);
    drop(conn.messages);
    let mut session: PlayerSession = conn.player.attach_empty();
    // Persist every applied control change, including set_output_delay
    // commands arriving from the server.
    let persistence = {
        let dir = data_dir.clone();
        let mut watch = session.controls();
        tokio::spawn(async move {
            while watch.changed().await.is_ok() {
                let controls = watch.borrow().clone();
                let _ = PersistedControls {
                    output_delay_ms: controls.output_delay_ms,
                    volume: controls.volume,
                    muted: controls.muted,
                }
                .save(&dir)
                .map_err(|error| log::warn!("Could not persist controls: {error}"));
            }
        })
    };
    let mut output = None;
    let result = receive_audio(&mut session, conn.clock_sync.clone(), &mut output).await;
    persistence.abort();
    session.shutdown().await;
    drop(output);
    drop(conn.guard);
    result
}
