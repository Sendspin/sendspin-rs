mod common;

use common::TestServer;
use sendspin::audio::decode::{Decoder, OpusDecoder, PcmDecoder};
use sendspin::audio::{
    AudioBuffer, AudioFormat, Codec, OutputError, PlayerEvent, PlayerOutput, PlayerStatus,
};
use sendspin::protocol::client::binary_types;
use sendspin::protocol::messages::{
    ArtworkSource, AudioFormatSpec, ImageFormat, Message, PlayerCommand, PlayerCommandType,
    PlayerState, PlayerStateCommand, PlayerStateUpdate, PlayerV1Support, ServerCommand,
    StreamArtworkChannelConfig, StreamArtworkConfig, StreamClear, StreamEnd, StreamPlayerConfig,
    StreamStart, StreamVisualizerConfig, VisualizerDataType,
};
use sendspin::roles::{ArtworkEvent, ArtworkOutput, VisualizerEvent, VisualizerOutput};
use sendspin::sync::ClockSync;
use sendspin::{Clock, MemoryStore, ProtocolClientBuilder};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::protocol::Role;
use tokio_tungstenite::{tungstenite::Message as WsMessage, WebSocketStream};

fn player_support() -> PlayerV1Support {
    let format = |codec: &str, bit_depth| AudioFormatSpec {
        codec: codec.into(),
        channels: 2,
        sample_rate: 48_000,
        bit_depth,
    };
    PlayerV1Support {
        supported_formats: vec![format("opus", 16), format("pcm", 24), format("pcm", 16)],
        buffer_capacity: 50 * 1024 * 1024,
        supported_commands: vec![],
    }
}

fn command_capable_state() -> PlayerState {
    PlayerState {
        volume: Some(100),
        muted: Some(false),
        supported_commands: vec![
            PlayerStateCommand::Volume,
            PlayerStateCommand::Mute,
            PlayerStateCommand::SetOutputDelay,
        ],
        ..Default::default()
    }
}

#[derive(Clone, Default)]
struct Events(Arc<Mutex<Vec<String>>>);

#[derive(Clone)]
struct RecordedOutput {
    commits: Arc<Mutex<Vec<AudioBufferRecord>>>,
    clears: Arc<Mutex<usize>>,
    volumes: Arc<Mutex<Vec<u8>>>,
    effects: watch::Sender<OutputState>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OutputState {
    clear_count: usize,
    volume: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AudioBufferRecord {
    timestamp: i64,
    samples: Arc<[i32]>,
    format: AudioFormat,
}

impl RecordedOutput {
    fn new() -> (Self, watch::Receiver<OutputState>) {
        let (effects, receiver) = watch::channel(OutputState {
            clear_count: 0,
            volume: 0,
        });
        (
            Self {
                commits: Arc::new(Mutex::new(Vec::new())),
                clears: Arc::new(Mutex::new(0)),
                volumes: Arc::new(Mutex::new(Vec::new())),
                effects,
            },
            receiver,
        )
    }
}

impl Default for RecordedOutput {
    fn default() -> Self {
        Self::new().0
    }
}

#[derive(Clone)]
struct GatedOutput {
    entered: Arc<tokio::sync::Notify>,
    applied: Arc<Mutex<Vec<u8>>>,
    gate_enabled: Arc<AtomicBool>,
}

impl PlayerOutput for GatedOutput {
    fn commit(&self, _: AudioBuffer) -> Result<(), OutputError> {
        Ok(())
    }
    fn clear(&self) -> Result<(), OutputError> {
        Ok(())
    }
    fn set_volume(&self, volume: u8) -> Result<(), OutputError> {
        self.applied.lock().unwrap().push(volume);
        if self.gate_enabled.load(Ordering::Acquire) {
            self.entered.notify_one();
        }
        Ok(())
    }
    fn set_mute(&self, _: bool) -> Result<(), OutputError> {
        Ok(())
    }
    fn set_output_delay(&self, _: u16) -> Result<(), OutputError> {
        Ok(())
    }
}

impl PlayerOutput for RecordedOutput {
    fn commit(&self, buffer: AudioBuffer) -> Result<(), OutputError> {
        self.commits.lock().unwrap().push(AudioBufferRecord {
            timestamp: buffer.timestamp,
            samples: buffer.samples,
            format: buffer.format,
        });
        Ok(())
    }
    fn clear(&self) -> Result<(), OutputError> {
        let count = {
            let mut clears = self.clears.lock().unwrap();
            *clears += 1;
            *clears
        };
        let volume = *self.volumes.lock().unwrap().last().unwrap_or(&0);
        self.effects.send_replace(OutputState {
            clear_count: count,
            volume,
        });
        Ok(())
    }
    fn set_volume(&self, volume: u8) -> Result<(), OutputError> {
        self.volumes.lock().unwrap().push(volume);
        let clear_count = *self.clears.lock().unwrap();
        self.effects.send_replace(OutputState {
            clear_count,
            volume,
        });
        Ok(())
    }
    fn set_mute(&self, _: bool) -> Result<(), OutputError> {
        Ok(())
    }
    fn set_output_delay(&self, _: u16) -> Result<(), OutputError> {
        Ok(())
    }
}
impl PlayerOutput for Events {
    fn commit(&self, _: AudioBuffer) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("audio".into());
        Ok(())
    }
    fn clear(&self) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("clear".into());
        Ok(())
    }
    fn set_volume(&self, _: u8) -> Result<(), OutputError> {
        Ok(())
    }
    fn set_mute(&self, _: bool) -> Result<(), OutputError> {
        Ok(())
    }
    fn set_output_delay(&self, _: u16) -> Result<(), OutputError> {
        Ok(())
    }
}
impl ArtworkOutput for Events {
    type Prepared = Vec<u8>;
    fn commit(&self, _: u8, _: Vec<u8>) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("artwork".into());
        Ok(())
    }
    fn end(&self) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("art-end".into());
        Ok(())
    }
}
impl VisualizerOutput for Events {
    type Prepared = Vec<u8>;
    fn commit(&self, _: Vec<u8>) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("visualizer".into());
        Ok(())
    }
    fn clear(&self) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("viz-clear".into());
        Ok(())
    }
    fn end(&self) -> Result<(), OutputError> {
        self.0.lock().unwrap().push("viz-end".into());
        Ok(())
    }
}

struct FakeClock {
    current: std::sync::atomic::AtomicI64,
}
impl FakeClock {
    fn new() -> Self {
        Self {
            current: std::sync::atomic::AtomicI64::new(1_000),
        }
    }
    fn set(&self, value: i64) {
        self.current
            .store(value, std::sync::atomic::Ordering::Release);
    }
}
impl Clock for FakeClock {
    fn now_micros(&self) -> i64 {
        self.current.load(std::sync::atomic::Ordering::Acquire)
    }
}

struct Fixture {
    client: sendspin::ProtocolClient,
    server_tx: mpsc::UnboundedSender<WsMessage>,
    clock: Arc<FakeClock>,
    observed: mpsc::UnboundedReceiver<Message>,
}

async fn fixture() -> Fixture {
    fixture_with(None, true).await
}

async fn fixture_with(
    initial_player_state: Option<PlayerState>,
    automatic_player_state: bool,
) -> Fixture {
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);
    let client_ws = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
    let server_ws = WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
    let (server_tx, mut commands) = mpsc::unbounded_channel();
    let (observed_tx, mut observed) = mpsc::unbounded_channel();
    let clock = Arc::new(FakeClock::new());
    let server_clock = clock.clone();
    tokio::spawn(async move {
        let (mut server, _) = TestServer::handshake(server_ws).await;
        server
            .activate(vec![
                "player@v1".into(),
                "artwork@v1".into(),
                "visualizer@v1".into(),
            ])
            .await;
        // Answer every client/time until the client has synchronized and
        // sends its initial client/state; tests observe and answer later
        // bursts themselves. The clock advances so the filter accepts each
        // burst's best reply.
        let mut startup = true;
        loop {
            tokio::select! {
                command = commands.recv() => match command {
                    Some(frame) => server.send_frame(frame).await,
                    None => break,
                },
                json = server.recv_json() => {
                    let Some(json) = json else { break };
                    let message = serde_json::from_str::<Message>(&json).unwrap();
                    match message {
                        Message::ClientTime(time) if startup => {
                            // Advance enough that the filter's half-RTT
                            // max_error stays positive and accepts the sample.
                            server_clock.set(server_clock.now_micros() + 1_000);
                            server.answer_time(&time).await;
                        }
                        message => {
                            if matches!(message, Message::ClientState(_)) {
                                startup = false;
                            }
                            let _ = observed_tx.send(message);
                        }
                    }
                }
            }
        }
    });
    let clock_trait: Arc<dyn Clock> = clock.clone();
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .unpaired_access(true)
        .name("Role events".into())
        .player_v1_support(player_support())
        .automatic_player_state(automatic_player_state);
    let builder = match initial_player_state {
        Some(player) => builder.initial_player_state(player).build(),
        None => builder.build(),
    }
    .clock(clock_trait);
    let client = timeout(Duration::from_secs(5), builder.accept(client_ws))
        .await
        .expect("accept timeout")
        .expect("accept");
    let observed_message = timeout(Duration::from_secs(5), observed.recv())
        .await
        .expect("client/state timeout")
        .expect("client/state frame");
    assert!(matches!(observed_message, Message::ClientState(_)));
    Fixture {
        client,
        server_tx,
        clock,
        observed,
    }
}

fn player_start(codec: &str) -> Message {
    Message::StreamStart(StreamStart {
        server_transmitted: 1_000,
        player: Some(StreamPlayerConfig {
            codec: codec.into(),
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            codec_header: None,
        }),
        artwork: None,
        visualizer: None,
    })
}
fn audio(timestamp: i64, data: &[u8]) -> WsMessage {
    let mut frame = vec![binary_types::PLAYER_AUDIO];
    frame.extend_from_slice(&timestamp.to_be_bytes());
    frame.extend_from_slice(&500u32.to_be_bytes());
    frame.extend_from_slice(data);
    WsMessage::Binary(frame.into())
}
fn event_buffer(timestamp: i64, codec: Codec) -> AudioBuffer {
    AudioBuffer {
        timestamp,
        samples: Arc::from([0i32, 0i32]),
        format: AudioFormat {
            codec,
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            codec_header: None,
        },
    }
}

async fn queued_codec_transition(first: Codec) {
    let f = fixture().await;
    let mut split = f.client.split();
    let output = RecordedOutput::default();
    let mut session = split.player.attach(output.clone());
    let pcm_data = [0, 1, 2, 3];
    let opus_data = [0xff, 0x41, 0x03, 0xff, 0xfe, 0, 0, 0];
    let (first_codec, second_codec) = match first {
        Codec::Pcm => ("pcm", "opus"),
        Codec::Opus => ("opus", "pcm"),
        _ => unreachable!(),
    };
    f.server_tx
        .send(
            serde_json::to_string(&player_start(first_codec))
                .unwrap()
                .into(),
        )
        .unwrap();
    f.server_tx
        .send(audio(
            10,
            if first == Codec::Pcm {
                &pcm_data
            } else {
                &opus_data
            },
        ))
        .unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&player_start(second_codec))
                .unwrap()
                .into(),
        )
        .unwrap();
    f.server_tx
        .send(audio(
            20,
            if first == Codec::Pcm {
                &opus_data
            } else {
                &pcm_data
            },
        ))
        .unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand { player: None }))
                .unwrap()
                .into(),
        )
        .unwrap();
    match timeout(Duration::from_secs(5), split.messages.recv())
        .await
        .unwrap()
    {
        Some(Message::ServerCommand(ServerCommand { player: None })) => {}
        other => panic!("expected queue marker, got {other:?}"),
    }

    let expected_codecs = if first == Codec::Pcm {
        [(10, Codec::Pcm), (20, Codec::Opus)]
    } else {
        [(10, Codec::Opus), (20, Codec::Pcm)]
    };
    let mut works = Vec::new();
    for (expected_timestamp, expected_codec) in expected_codecs {
        let config = match timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap()
            .unwrap()
        {
            PlayerEvent::Start(config) => config,
            other => panic!("expected start before timestamp {expected_timestamp}, got {other:?}"),
        };
        assert_eq!(
            config.codec,
            if expected_codec == Codec::Pcm {
                "pcm"
            } else {
                "opus"
            }
        );
        assert_eq!(config.sample_rate, 48_000);
        assert_eq!(config.channels, 2);
        assert_eq!(config.bit_depth, 16);
        let codec = match config.codec.as_str() {
            "pcm" => Codec::Pcm,
            "opus" => Codec::Opus,
            other => panic!("unexpected codec {other}"),
        };
        let format = AudioFormat {
            codec,
            sample_rate: config.sample_rate,
            channels: config.channels,
            bit_depth: config.bit_depth,
            codec_header: None,
        };
        let decoder: Box<dyn Decoder> = match codec {
            Codec::Pcm => Box::new(PcmDecoder::new(config.bit_depth)),
            Codec::Opus => Box::new(OpusDecoder::new(config.sample_rate, config.channels).unwrap()),
            _ => unreachable!(),
        };
        let work = match timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap()
            .unwrap()
        {
            PlayerEvent::Audio(work) => work,
            other => panic!("expected audio at timestamp {expected_timestamp}, got {other:?}"),
        };
        assert_eq!(work.timestamp(), expected_timestamp);
        assert_eq!(
            work.format().map(|format| format.codec.as_str()),
            Some(config.codec.as_str()),
            "work must carry the format in effect when it was received"
        );
        let expected_data = match codec {
            Codec::Pcm => &pcm_data[..],
            Codec::Opus => &opus_data[..],
            _ => unreachable!(),
        };
        assert_eq!(work.data(), expected_data);
        let decoded_actual = decoder.decode(work.data()).unwrap();
        works.push((work, decoded_actual, format));
    }
    let pcm_reference = PcmDecoder::new(16).decode(&pcm_data).unwrap();
    let opus_reference = OpusDecoder::new(48_000, 2)
        .unwrap()
        .decode(&opus_data)
        .unwrap();
    for (work, decoded_actual, format) in works {
        let timestamp = work.timestamp();
        assert!(work
            .commit(AudioBuffer {
                timestamp,
                samples: decoded_actual,
                format,
            })
            .is_ok());
    }
    let records = output.commits.lock().unwrap().clone();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].timestamp, 10);
    assert_eq!(records[1].timestamp, 20);
    assert_eq!(
        records[0].format.codec,
        if first == Codec::Pcm {
            Codec::Pcm
        } else {
            Codec::Opus
        }
    );
    assert_eq!(
        records[1].format.codec,
        if first == Codec::Pcm {
            Codec::Opus
        } else {
            Codec::Pcm
        }
    );
    assert_eq!(
        records[0].samples.as_ref(),
        if first == Codec::Pcm {
            pcm_reference.as_ref()
        } else {
            opus_reference.as_ref()
        }
    );
    assert_eq!(
        records[1].samples.as_ref(),
        if first == Codec::Pcm {
            opus_reference.as_ref()
        } else {
            pcm_reference.as_ref()
        }
    );
    assert_ne!(opus_reference.as_ref(), pcm_reference.as_ref());
    // A compatible format change retains the output: neither a session
    // clear event nor an output clear separates the two epochs.
    // A real stream/clear still clears afterward.
    assert_eq!(
        *output.clears.lock().unwrap(),
        0,
        "compatible format change must not clear the output"
    );
    f.server_tx
        .send(
            serde_json::to_string(&Message::StreamClear(StreamClear {
                server_transmitted: 1_000,
                roles: None,
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    match timeout(Duration::from_secs(5), session.recv())
        .await
        .expect("clear event")
        .unwrap()
    {
        PlayerEvent::Clear => {}
        other => panic!("expected clear after the transition, got {other:?}"),
    }
    timeout(Duration::from_secs(5), async {
        while *output.clears.lock().unwrap() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the real stream/clear must still clear the output");
}

#[tokio::test]
async fn artwork_stream_update_with_disabled_channel_replaces_configuration() {
    // aiosendspin omits format/width/height on a channel whose source is none,
    // e.g. in the stream/start following a channel change. The update must
    // reach the artwork role instead of being dropped as unparseable, which
    // would leave the role running with its stale configuration.
    let f = fixture().await;
    let split = f.client.split();
    let mut artwork = split.artwork.attach(Events::default());
    f.server_tx
        .send(
            serde_json::json!({
                "type": "stream/start",
                "payload": {
                    "server_transmitted": 1000,
                    "artwork": {
                        "channels": [
                            { "source": "album", "format": "jpeg", "width": 800, "height": 800 },
                            { "source": "artist", "format": "png", "width": 400, "height": 400 }
                        ]
                    }
                }
            })
            .to_string()
            .into(),
        )
        .unwrap();
    let Some(ArtworkEvent::Start(initial)) = timeout(Duration::from_secs(5), artwork.recv())
        .await
        .expect("initial artwork stream/start was not delivered")
    else {
        panic!("expected initial artwork start");
    };
    assert_eq!(initial.channels[1].source, ArtworkSource::Artist);

    f.server_tx
        .send(
            serde_json::json!({
                "type": "stream/start",
                "payload": {
                    "server_transmitted": 1000,
                    "artwork": {
                        "channels": [
                            { "source": "album", "format": "jpeg", "width": 800, "height": 800 },
                            { "source": "none" }
                        ]
                    }
                }
            })
            .to_string()
            .into(),
        )
        .unwrap();
    let Some(ArtworkEvent::Start(updated)) = timeout(Duration::from_secs(5), artwork.recv())
        .await
        .expect("artwork stream/start with a disabled channel was dropped")
    else {
        panic!("expected updated artwork start");
    };
    assert_eq!(updated.channels.len(), 2);
    let enabled = &updated.channels[0];
    assert_eq!(enabled.format, Some(ImageFormat::Jpeg));
    assert_eq!(enabled.width, Some(800));
    assert_eq!(enabled.height, Some(800));
    let disabled = &updated.channels[1];
    assert_eq!(disabled.source, ArtworkSource::None);
    assert_eq!(disabled.format, None);
    assert_eq!(disabled.width, None);
    assert_eq!(disabled.height, None);

    // The stream stays usable: artwork chunks after the update still decode.
    f.server_tx
        .send(WsMessage::Binary(
            vec![binary_types::ARTWORK_CHANNEL_0, 0, 0, 0, 0, 0, 0, 0, 1, 7].into(),
        ))
        .unwrap();
    match timeout(Duration::from_secs(5), artwork.recv())
        .await
        .expect("artwork chunk was not delivered after the stream update")
    {
        Some(ArtworkEvent::Data(work)) => assert_eq!(work.data(), &[7]),
        _ => panic!("expected artwork data after the stream update"),
    }
}

#[tokio::test]
async fn queued_pcm_to_opus_decodes_in_order() {
    queued_codec_transition(Codec::Pcm).await;
}

#[tokio::test]
async fn queued_opus_to_pcm_decodes_in_order() {
    queued_codec_transition(Codec::Opus).await;
}

#[tokio::test]
async fn artwork_and_visualizer_roles_stay_independent_without_player_stream() {
    let f = fixture().await;
    let split = f.client.split();
    let mut artwork = split.artwork.attach(Events::default());
    let mut visualizer = split.visualizer.attach(Events::default());
    let start = Message::StreamStart(StreamStart {
        server_transmitted: 1_000,
        player: None,
        artwork: Some(StreamArtworkConfig {
            channels: vec![StreamArtworkChannelConfig {
                source: ArtworkSource::Album,
                format: Some(ImageFormat::Png),
                width: Some(2),
                height: Some(2),
            }],
        }),
        visualizer: Some(StreamVisualizerConfig {
            types: vec![VisualizerDataType::Loudness],
            rate_max: 10,
            tracks_downbeats: None,
            spectrum: None,
        }),
    });
    f.server_tx
        .send(serde_json::to_string(&start).unwrap().into())
        .unwrap();
    f.server_tx
        .send(WsMessage::Binary(
            vec![binary_types::ARTWORK_CHANNEL_0, 0, 0, 0, 0, 0, 0, 0, 1, 7].into(),
        ))
        .unwrap();
    f.server_tx
        .send(WsMessage::Binary(
            vec![binary_types::VISUALIZER_LOUDNESS, 0, 0, 0, 0, 0, 0, 0, 2, 9].into(),
        ))
        .unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(5), artwork.recv())
            .await
            .unwrap(),
        Some(ArtworkEvent::Start(_))
    ));
    assert!(matches!(
        timeout(Duration::from_secs(5), visualizer.recv())
            .await
            .unwrap(),
        Some(VisualizerEvent::Start(_))
    ));
    match timeout(Duration::from_secs(5), artwork.recv())
        .await
        .unwrap()
        .unwrap()
    {
        ArtworkEvent::Data(work) => {
            assert_eq!(work.channel(), 0);
            assert_eq!(work.timestamp(), 1);
            assert!(!work.is_clear());
            assert_eq!(work.data(), &[7]);
            assert!(work.commit(vec![7]).is_ok());
        }
        _ => panic!("expected artwork data"),
    }
    match timeout(Duration::from_secs(5), visualizer.recv())
        .await
        .unwrap()
        .unwrap()
    {
        VisualizerEvent::Data(work) => {
            assert_eq!(work.type_id(), 16);
            assert_eq!(work.timestamp(), 2);
            assert_eq!(work.data(), &[9]);
            assert!(work.commit(vec![9]).is_ok());
        }
        _ => panic!("expected visualizer data"),
    }
}

#[tokio::test]
async fn urgent_clear_volume_end_and_malformed_input_preserve_new_media() {
    let f = fixture_with(Some(command_capable_state()), true).await;
    let split = f.client.split();
    let (output, mut effects) = RecordedOutput::new();
    let mut session = split.player.attach(output.clone());
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(1, &[1, 2])).unwrap();
    match timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
    {
        Some(PlayerEvent::Start(config)) => assert_eq!(config.codec, "pcm"),
        other => panic!("expected initial start, got {other:?}"),
    }
    let held = match timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
    {
        Some(PlayerEvent::Audio(work)) => work,
        other => panic!("expected held pre-boundary audio, got {other:?}"),
    };
    f.server_tx
        .send(WsMessage::Binary(vec![0x7F, 1, 2].into()))
        .unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::StreamClear(StreamClear {
                server_transmitted: 1_000,
                roles: None,
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand {
                player: Some(PlayerCommand {
                    command: PlayerCommandType::Volume,
                    volume: Some(42),
                    mute: None,
                    output_delay_ms: None,
                }),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::StreamEnd(StreamEnd {
                roles: Some(vec!["player".into()]),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(2, &[3, 4])).unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            effects.changed().await.expect("effects watch closed");
            let state = effects.borrow().clone();
            if state.clear_count >= 1 && state.volume == 42 {
                break;
            }
        }
    })
    .await
    .expect("effects did not reach clear+volume state");
    let mut events = Vec::new();
    let mut new_work = None;
    for _ in 0..4 {
        match timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap()
        {
            Some(PlayerEvent::Clear) => events.push("clear"),
            Some(PlayerEvent::End) => events.push("end"),
            Some(PlayerEvent::Start(config)) => {
                assert_eq!(config.codec, "pcm");
                events.push("start");
            }
            Some(PlayerEvent::Audio(work)) => {
                assert_eq!(work.timestamp(), 2);
                assert_eq!(work.data(), &[3, 4]);
                events.push("audio");
                new_work = Some(work);
            }
            Some(PlayerEvent::OutputLost(error)) => panic!("unexpected output loss: {error}"),
            None => panic!("session closed after malformed/boundary input"),
        }
    }
    assert_eq!(events, ["clear", "end", "start", "audio"]);
    assert_eq!(
        held.commit(event_buffer(1, Codec::Pcm)),
        Err(sendspin::audio::CommitRejected::Obsolete)
    );
    let new_work = new_work.expect("new audio");
    let samples = PcmDecoder::new(16).decode(new_work.data()).unwrap();
    assert_eq!(
        new_work.commit(AudioBuffer {
            timestamp: 2,
            samples,
            format: AudioFormat {
                codec: Codec::Pcm,
                sample_rate: 48_000,
                channels: 2,
                bit_depth: 16,
                codec_header: None
            },
        }),
        Ok(())
    );
    assert_eq!(output.volumes.lock().unwrap().as_slice(), &[100, 42]);
    assert_eq!(*output.clears.lock().unwrap(), 1);
    assert_eq!(output.commits.lock().unwrap().len(), 1);
    assert_eq!(output.commits.lock().unwrap()[0].timestamp, 2);
}

#[tokio::test]
async fn preparation_worker_blocked_before_decode_does_not_block_urgent_controls() {
    let f = fixture_with(Some(command_capable_state()), true).await;
    let split = f.client.split();
    let (output, mut effects) = RecordedOutput::new();
    let mut session = split.player.attach(output.clone());
    let mut controls = session.controls();
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(11, &[1, 2])).unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::Start(_))
    ));
    let work = match timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
    {
        Some(PlayerEvent::Audio(work)) => work,
        other => panic!("expected audio work, got {other:?}"),
    };

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        entered_tx.send(()).unwrap();
        release_rx.recv().unwrap();
        let samples = PcmDecoder::new(16).decode(work.data()).unwrap();
        work.commit(AudioBuffer {
            timestamp: 11,
            samples,
            format: AudioFormat {
                codec: Codec::Pcm,
                sample_rate: 48_000,
                channels: 2,
                bit_depth: 16,
                codec_header: None,
            },
        })
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("preparation worker did not enter");

    f.server_tx
        .send(
            serde_json::to_string(&Message::StreamClear(StreamClear {
                server_transmitted: 1_000,
                roles: None,
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand {
                player: Some(PlayerCommand {
                    command: PlayerCommandType::Volume,
                    volume: Some(42),
                    mute: None,
                    output_delay_ms: None,
                }),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    timeout(Duration::from_secs(5), async {
        loop {
            if effects.borrow().clear_count >= 1 && effects.borrow().volume == 42 {
                break;
            }
            effects.changed().await.unwrap();
        }
    })
    .await
    .expect("urgent controls did not apply while preparation was blocked");
    timeout(Duration::from_secs(5), async {
        loop {
            if controls.borrow().volume == 42 {
                break;
            }
            controls.changed().await.unwrap();
        }
    })
    .await
    .expect("controls watch did not publish volume 42");

    release_tx.send(()).unwrap();
    assert_eq!(
        worker.join().unwrap(),
        Err(sendspin::audio::CommitRejected::Obsolete)
    );
    assert!(output.commits.lock().unwrap().is_empty());
}

#[tokio::test]
async fn clock_reply_uses_observed_client_time_and_graceful_peer_close_rejects_held_work() {
    let mut f = fixture().await;
    let t1 = match timeout(Duration::from_secs(5), f.observed.recv())
        .await
        .unwrap()
    {
        Some(Message::ClientTime(time)) => time.client_transmitted,
        other => panic!("expected an observed ClientTime before reply, got {other:?}"),
    };
    let mut split = f.client.split();
    let mut session = split.player.attach(Events::default());
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(3, &[1, 2])).unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::Start(_))
    ));
    let work = match timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
    {
        Some(PlayerEvent::Audio(work)) => work,
        Some(other) => panic!("expected audio before close, got {other:?}"),
        None => panic!("session terminated before audio"),
    };
    answer_time_burst(&mut f.observed, &f.server_tx, &f.clock, t1, &[1_000; 8]).await;
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand { player: None }))
                .unwrap()
                .into(),
        )
        .unwrap();
    match timeout(Duration::from_secs(5), split.messages.recv())
        .await
        .unwrap()
    {
        Some(Message::ServerCommand(_)) => {}
        other => panic!("expected router-processed general marker, got {other:?}"),
    }
    f.server_tx.send(WsMessage::Close(None)).unwrap();
    assert!(timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
        .is_none());
    assert!(matches!(
        work.commit(event_buffer(3, Codec::Pcm)),
        Err(sendspin::audio::CommitRejected::Closed)
    ));
    timeout(Duration::from_secs(5), session.shutdown())
        .await
        .expect("session shutdown timed out");
    assert_eq!(split.clock_sync.lock().rtt_micros(), Some(1_000));
}

async fn next_client_time(observed: &mut mpsc::UnboundedReceiver<Message>) -> i64 {
    loop {
        match timeout(Duration::from_secs(5), observed.recv())
            .await
            .expect("client/time timeout")
        {
            Some(Message::ClientTime(time)) => return time.client_transmitted,
            Some(_) => {}
            None => panic!("server task ended"),
        }
    }
}

/// Answers the burst whose first `client/time` carried `t1`, replying to
/// message `i` after `rtts[i]` µs, and returns the next burst's first `t1`.
async fn answer_time_burst(
    observed: &mut mpsc::UnboundedReceiver<Message>,
    server_tx: &mpsc::UnboundedSender<WsMessage>,
    clock: &FakeClock,
    mut t1: i64,
    rtts: &[i64],
) -> i64 {
    for rtt in rtts {
        assert!(
            timeout(Duration::from_millis(50), next_client_time(observed))
                .await
                .is_err(),
            "client/time sent before the previous reply"
        );
        clock.set(t1 + rtt);
        let reply = Message::ServerTime(sendspin::protocol::messages::ServerTime {
            client_transmitted: t1,
            server_received: t1,
            server_transmitted: t1,
        });
        server_tx
            .send(serde_json::to_string(&reply).unwrap().into())
            .unwrap();
        t1 = next_client_time(observed).await;
    }
    t1
}

#[tokio::test]
async fn time_sync_feeds_only_the_lowest_max_error_reply_of_each_burst() {
    let mut f = fixture().await;
    let clock_sync = f.client.clock_sync();
    let first = next_client_time(&mut f.observed).await;
    // The fixture's startup bursts already synchronized the shared filter;
    // reset it so this test measures a cold filter against the burst that is
    // now waiting for its first reply.
    *clock_sync.lock() = ClockSync::new(f.clock.clone());
    let last = answer_time_burst(
        &mut f.observed,
        &f.server_tx,
        &f.clock,
        first,
        &[900, 700, 300, 500, 800, 400, 600],
    )
    .await;
    assert_eq!(clock_sync.lock().rtt_micros(), None);
    let second = answer_time_burst(&mut f.observed, &f.server_tx, &f.clock, last, &[1_000]).await;
    assert_eq!(clock_sync.lock().rtt_micros(), Some(300));
    assert!(!clock_sync.lock().is_synchronized());

    // A burst with no max_error above 0 feeds nothing, so the next burst
    // waits a second instead of starting right away.
    let burst_start = std::time::Instant::now();
    let second = answer_time_burst(&mut f.observed, &f.server_tx, &f.clock, second, &[0; 8]).await;
    assert_eq!(clock_sync.lock().rtt_micros(), Some(300));
    assert!(burst_start.elapsed() >= Duration::from_millis(900));

    answer_time_burst(
        &mut f.observed,
        &f.server_tx,
        &f.clock,
        second,
        &[0, 200, 0, 200, 200, 200, 200, 200],
    )
    .await;
    assert_eq!(clock_sync.lock().rtt_micros(), Some(200));
    assert!(clock_sync.lock().is_synchronized());
}

async fn next_state(
    observed: &mut mpsc::UnboundedReceiver<Message>,
) -> sendspin::protocol::messages::ClientState {
    loop {
        if let Message::ClientState(state) = timeout(Duration::from_secs(5), observed.recv())
            .await
            .unwrap()
            .unwrap()
        {
            return state;
        }
    }
}

#[tokio::test]
async fn reporter_waits_for_applied_output_and_preserves_initial_fields() {
    let initial = PlayerState {
        volume: Some(80),
        muted: Some(false),
        output_delay_ms: 7,
        required_lead_time_ms: 120,
        min_buffer_ms: 240,
        supported_commands: vec![
            PlayerStateCommand::Volume,
            PlayerStateCommand::SetOutputDelay,
        ],
        format: None,
    };
    let mut f = fixture_with(Some(initial), true).await;
    let split = f.client.split();
    let entered = Arc::new(tokio::sync::Notify::new());
    let entered_wait = Arc::clone(&entered);
    let gate_enabled = Arc::new(AtomicBool::new(false));
    let output = GatedOutput {
        entered,
        applied: Arc::new(Mutex::new(Vec::new())),
        gate_enabled: Arc::clone(&gate_enabled),
    };
    let mut session = split.player.attach(output);
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(1, &[1, 2])).unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::Start(_))
    ));
    gate_enabled.store(true, Ordering::Release);
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand {
                player: Some(PlayerCommand {
                    command: PlayerCommandType::Volume,
                    volume: Some(41),
                    mute: None,
                    output_delay_ms: None,
                }),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    entered_wait.notified().await;
    let state = next_state(&mut f.observed).await;
    let player = state.player.unwrap();
    assert_eq!(player.volume, Some(41));
    assert_eq!(player.required_lead_time_ms, 120);
    assert_eq!(player.min_buffer_ms, 240);
    assert_eq!(
        player.supported_commands,
        vec![
            PlayerStateCommand::Volume,
            PlayerStateCommand::SetOutputDelay
        ]
    );
}

#[tokio::test]
async fn reporter_omits_disabled_fields_and_deduplicates_local_controls() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: None,
            muted: None,
            output_delay_ms: 3,
            supported_commands: vec![PlayerStateCommand::SetOutputDelay],
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand {
                player: Some(PlayerCommand {
                    command: PlayerCommandType::SetOutputDelay,
                    volume: None,
                    mute: None,
                    output_delay_ms: Some(19),
                }),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    let player = next_state(&mut f.observed).await.player.unwrap();
    assert_eq!(player.output_delay_ms, 19);
    assert_eq!(player.volume, None);
    assert_eq!(player.muted, None);
    session
        .update_controls(sendspin::audio::ControlUpdate {
            output_delay_ms: Some(22),
            ..Default::default()
        })
        .unwrap();
    let player = next_state(&mut f.observed).await.player.unwrap();
    assert_eq!(player.output_delay_ms, 22);
    assert!(
        f.observed.try_recv().is_err(),
        "equal local controls are deduplicated"
    );
}

#[tokio::test]
async fn external_source_suppresses_auto_reports_and_exit_merges_partial_state() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(50),
            muted: Some(false),
            output_delay_ms: 4,
            required_lead_time_ms: 9,
            min_buffer_ms: 18,
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    split.sender.enter_external_source().await.unwrap();
    assert!(!next_state(&mut f.observed).await.available);
    session
        .update_controls(sendspin::audio::ControlUpdate {
            volume: Some(33),
            ..Default::default()
        })
        .unwrap();
    assert!(
        f.observed.try_recv().is_err(),
        "external source suppresses automatic player reports"
    );
    split
        .sender
        .exit_external_source(Some(PlayerStateUpdate {
            muted: Some(true),
            ..Default::default()
        }))
        .await
        .unwrap();
    let state = next_state(&mut f.observed).await;
    let player = state.player.unwrap();
    assert!(state.available);
    assert_eq!(player.volume, Some(33));
    assert_eq!(player.muted, Some(true));
    assert_eq!(player.required_lead_time_ms, 9);
    assert_eq!(player.min_buffer_ms, 18);
}

#[tokio::test]
async fn manual_partial_player_state_persists_into_next_automatic_report() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(60),
            muted: Some(false),
            output_delay_ms: 1,
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    split
        .sender
        .set_player_state(PlayerStateUpdate {
            required_lead_time_ms: Some(77),
            min_buffer_ms: Some(88),
            ..Default::default()
        })
        .await
        .unwrap();
    let _ = next_state(&mut f.observed).await;
    session
        .update_controls(sendspin::audio::ControlUpdate {
            volume: Some(61),
            ..Default::default()
        })
        .unwrap();
    let player = next_state(&mut f.observed).await.player.unwrap();
    assert_eq!(player.volume, Some(61));
    assert_eq!(player.required_lead_time_ms, 77);
    assert_eq!(player.min_buffer_ms, 88);
}

#[tokio::test]
async fn automatic_player_state_false_keeps_manual_marker_order_without_auto_report() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(70),
            ..Default::default()
        }),
        false,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    split
        .sender
        .set_player_state(PlayerStateUpdate {
            min_buffer_ms: Some(12),
            ..Default::default()
        })
        .await
        .expect("opt-out sender writes manual state directly");
    let state = next_state(&mut f.observed).await;
    assert_eq!(state.player.unwrap().min_buffer_ms, 12);
    session
        .update_controls(sendspin::audio::ControlUpdate {
            volume: Some(71),
            ..Default::default()
        })
        .unwrap();
    while f.observed.try_recv().is_ok() {}
    assert!(
        f.observed.try_recv().is_err(),
        "opt-out does not start a reporter"
    );
}

#[tokio::test]
async fn player_state_update_retains_full_state_for_next_auto_report() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(60),
            muted: Some(false),
            output_delay_ms: 1,
            required_lead_time_ms: 77,
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    split
        .sender
        .set_player_state(PlayerStateUpdate {
            min_buffer_ms: Some(88),
            ..Default::default()
        })
        .await
        .unwrap();
    let state = next_state(&mut f.observed).await;
    assert_eq!(state.player.unwrap().required_lead_time_ms, 77);
    session
        .update_controls(sendspin::audio::ControlUpdate {
            volume: Some(61),
            ..Default::default()
        })
        .unwrap();
    let player = next_state(&mut f.observed).await.player.unwrap();
    assert_eq!(player.volume, Some(61));
    assert_eq!(player.min_buffer_ms, 88);
    assert_eq!(player.required_lead_time_ms, 77);
}

#[tokio::test]
async fn unavailable_state_suppresses_pending_control_report() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(50),
            muted: Some(false),
            output_delay_ms: 4,
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    split
        .sender
        .send_message(Message::ClientState(
            sendspin::protocol::messages::ClientState {
                artwork: None,
                available: false,
                player: None,
            },
        ))
        .await
        .unwrap();
    assert!(!next_state(&mut f.observed).await.available);
    session
        .update_controls(sendspin::audio::ControlUpdate {
            volume: Some(30),
            ..Default::default()
        })
        .unwrap();
    assert!(f.observed.try_recv().is_err());
    split
        .sender
        .send_message(Message::ClientState(
            sendspin::protocol::messages::ClientState {
                artwork: None,
                available: true,
                player: Some(PlayerState {
                    muted: Some(true),
                    ..Default::default()
                }),
            },
        ))
        .await
        .unwrap();
    let state = next_state(&mut f.observed).await;
    let player = state.player.unwrap();
    assert_eq!(player.volume, Some(30));
    assert_eq!(player.muted, Some(true));
}

#[tokio::test]
async fn reporter_shutdown_does_not_write_client_state_after_goodbye() {
    let mut f = fixture().await;
    let client = f.client;
    client
        .disconnect(sendspin::protocol::messages::GoodbyeReason::Shutdown)
        .await
        .unwrap();
    while let Ok(message) = f.observed.try_recv() {
        assert!(
            !matches!(message, Message::ClientState(_)),
            "no post-goodbye state is emitted"
        );
    }
}

#[tokio::test]
async fn dropped_connection_guard_closes_session_and_rejects_held_work() {
    let f = fixture().await;
    let split = f.client.split();

    let mut session = split.player.attach(Events::default());
    let mut watch = session.status();
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(4, &[1, 2])).unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::Start(_))
    ));
    let work = match timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
    {
        Some(PlayerEvent::Audio(work)) => work,
        Some(other) => panic!("expected audio before guard drop, got {other:?}"),
        None => panic!("session terminated before audio"),
    };
    drop(split.guard);
    assert!(timeout(Duration::from_secs(5), watch.changed())
        .await
        .unwrap()
        .is_ok());
    let status = watch.borrow().clone();
    assert_eq!(status, PlayerStatus::Closed);
    assert!(matches!(
        work.commit(event_buffer(4, Codec::Pcm)),
        Err(sendspin::audio::CommitRejected::Closed)
    ));
    assert!(timeout(Duration::from_secs(5), session.recv())
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn server_command_outside_reported_capabilities_is_ignored() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(50),
            supported_commands: vec![],
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    let mut controls = session.controls();
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand {
                player: Some(PlayerCommand {
                    command: PlayerCommandType::Volume,
                    volume: Some(42),
                    mute: None,
                    output_delay_ms: None,
                }),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    // Give the command time to be routed; controls must stay unchanged and
    // no report may be emitted for a command we did not honor.
    assert!(timeout(Duration::from_millis(200), controls.changed())
        .await
        .is_err());
    assert_eq!(controls.borrow().volume, 50);
    // Drain briefly; other traffic (e.g. client/time) is fine, but an
    // ignored command must not produce a control-feedback client/state.
    while let Ok(maybe) = timeout(Duration::from_millis(200), f.observed.recv()).await {
        assert!(
            !matches!(maybe, Some(Message::ClientState(_))),
            "unsupported command must not produce a state report"
        );
    }
}

#[tokio::test]
async fn server_command_applies_once_capability_is_reported() {
    let mut f = fixture_with(
        Some(PlayerState {
            volume: Some(50),
            supported_commands: vec![],
            ..Default::default()
        }),
        true,
    )
    .await;
    let split = f.client.split();
    let session = split.player.attach(Events::default());
    let mut controls = session.controls();
    split
        .sender
        .set_player_state(PlayerStateUpdate {
            supported_commands: Some(vec![PlayerStateCommand::Volume]),
            ..Default::default()
        })
        .await
        .unwrap();
    // The capability takes effect only once the report has been written;
    // observing it on the server means the client is already honoring it.
    let state = next_state(&mut f.observed).await;
    assert_eq!(
        state.player.unwrap().supported_commands,
        vec![PlayerStateCommand::Volume]
    );
    f.server_tx
        .send(
            serde_json::to_string(&Message::ServerCommand(ServerCommand {
                player: Some(PlayerCommand {
                    command: PlayerCommandType::Volume,
                    volume: Some(42),
                    mute: None,
                    output_delay_ms: None,
                }),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    assert!(timeout(Duration::from_secs(5), controls.changed())
        .await
        .unwrap()
        .is_ok());
    assert_eq!(controls.borrow().volume, 42);
}

#[tokio::test]
async fn unavailable_client_discards_audio_but_processes_stream_lifecycle() {
    let mut f = fixture().await;
    let split = f.client.split();
    let mut session = split.player.attach(Events::default());
    split.sender.enter_external_source().await.unwrap();
    assert!(!next_state(&mut f.observed).await.available);
    // The server now knows the client is unavailable; audio sent afterward
    // must be discarded while the stream lifecycle keeps processing.
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    f.server_tx.send(audio(1, &[1, 2])).unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::StreamClear(StreamClear {
                server_transmitted: 1_000,
                roles: Some(vec!["player".into()]),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    f.server_tx.send(audio(2, &[3, 4])).unwrap();
    f.server_tx
        .send(
            serde_json::to_string(&Message::StreamEnd(StreamEnd {
                roles: Some(vec!["player".into()]),
            }))
            .unwrap()
            .into(),
        )
        .unwrap();
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::Start(_))
    ));
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::Clear)
    ));
    assert!(matches!(
        timeout(Duration::from_secs(5), session.recv())
            .await
            .unwrap(),
        Some(PlayerEvent::End)
    ));
    assert!(
        timeout(Duration::from_millis(200), session.recv())
            .await
            .is_err(),
        "audio received while unavailable must be discarded"
    );
}

#[tokio::test]
async fn short_audio_frame_closes_the_connection() {
    let f = fixture().await;
    let split = f.client.split();
    let mut session = split.player.attach(Events::default());
    f.server_tx
        .send(serde_json::to_string(&player_start("pcm")).unwrap().into())
        .unwrap();
    // A recognized player-audio frame shorter than the 13-byte header is a
    // protocol error: the spec requires the client to close the connection.
    f.server_tx
        .send(WsMessage::Binary(
            vec![binary_types::PLAYER_AUDIO, 1, 2].into(),
        ))
        .unwrap();
    // Pending events may be dropped with the connection; what matters is
    // that the session terminates rather than processing further frames.
    timeout(Duration::from_secs(5), async {
        while session.recv().await.is_some() {}
    })
    .await
    .expect("session must end after the fatal frame");
}
