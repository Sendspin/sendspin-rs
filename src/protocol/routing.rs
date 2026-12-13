//! Dispatches role messages into typed, generation-stamped events for role sinks.

use crate::audio::player_api::{PlayerProducer, PlayerReceiver};
use crate::audio::AppliedControls;
use crate::protocol::client::BinaryFrame;
use crate::protocol::messages::{
    ClientState, Message, PlayerCommandType, PlayerStateCommand, ServerCommand,
};
#[cfg(test)]
use crate::protocol::messages::{StreamClear, StreamStart};
use crate::role_core::ProducerError;
use crate::roles::{ArtworkProducer, ArtworkReceiver, VisualizerProducer, VisualizerReceiver};
use parking_lot::Mutex;
use std::sync::Arc;
use tokio::sync::mpsc::UnboundedSender;

const ROLE_PLAYER: &str = "player";
const ROLE_ARTWORK: &str = "artwork";
const ROLE_VISUALIZER: &str = "visualizer";

/// The client state the server is known to have received.
///
/// Updated only after a `client/state` has been written to the wire, so a
/// capability change takes effect exactly once the server could act on it:
/// widening before the report is meaningless (the server cannot know), and
/// a command sent before a removal report reached the server stays legal.
#[derive(Debug, Default)]
pub(crate) struct ReportedState {
    /// Latest reported availability; restrictive (`false`) until the initial
    /// `client/state` has been written.
    pub available: bool,
    /// Latest reported player command capabilities; empty until a player
    /// object has been written.
    pub supported_commands: Vec<PlayerStateCommand>,
}

impl ReportedState {
    /// Fold a successfully written `client/state` into the tracker. The
    /// caller passes the message as sent (after inactive-role stripping).
    pub fn note_written(&mut self, state: &ClientState) {
        self.available = state.available;
        if let Some(player) = &state.player {
            self.supported_commands
                .clone_from(&player.supported_commands);
        }
    }
}

/// Shared handle to the latest wire-confirmed client state.
pub(crate) type Reported = Arc<Mutex<ReportedState>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    Player,
    Artwork,
    Visualizer,
}

pub(crate) fn role_targets(roles: Option<&[String]>) -> Vec<Role> {
    roles.map_or_else(
        || vec![Role::Player, Role::Artwork, Role::Visualizer],
        |roles| {
            let mut targets = Vec::new();
            for role in roles.iter().filter_map(|role| match role.as_str() {
                ROLE_PLAYER => Some(Role::Player),
                ROLE_ARTWORK => Some(Role::Artwork),
                ROLE_VISUALIZER => Some(Role::Visualizer),
                _ => None,
            }) {
                if !targets.contains(&role) {
                    targets.push(role);
                }
            }
            targets
        },
    )
}

/// Owns the role and message destinations used by the receiving path.
pub(crate) struct ReceiveSinks {
    player: PlayerProducer,
    artwork: ArtworkProducer,
    visualizer: VisualizerProducer,
    messages: UnboundedSender<Message>,
    reported: Reported,
    player_open: bool,
    artwork_open: bool,
    visualizer_open: bool,
    messages_open: bool,
}

impl ReceiveSinks {
    pub(crate) fn channel(
        initial_controls: AppliedControls,
        reported: Reported,
    ) -> (
        Self,
        PlayerReceiver,
        ArtworkReceiver,
        VisualizerReceiver,
        tokio::sync::mpsc::UnboundedReceiver<Message>,
    ) {
        let (player, player_producer) = PlayerReceiver::channel(initial_controls);
        let (artwork, artwork_producer) = ArtworkReceiver::channel();
        let (visualizer, visualizer_producer) = VisualizerReceiver::channel();
        let (messages, message_rx) = tokio::sync::mpsc::unbounded_channel();
        (
            Self {
                player: player_producer,
                artwork: artwork_producer,
                visualizer: visualizer_producer,
                messages,
                reported,
                player_open: true,
                artwork_open: true,
                visualizer_open: true,
                messages_open: true,
            },
            player,
            artwork,
            visualizer,
            message_rx,
        )
    }

    pub(crate) fn supports_player_command(&self, command: PlayerStateCommand) -> bool {
        self.reported.lock().supported_commands.contains(&command)
    }

    pub(crate) fn close(&self) {
        self.player.close();
        self.artwork.close();
        self.visualizer.close();
    }

    fn producer_error(error: ProducerError, destination: &str, open: &mut bool) {
        let ProducerError::ReceiverClosed = error;
        *open = false;
        log::debug!("{} receiver closed; disabling destination", destination);
    }

    pub(crate) fn dispatch_binary(&mut self, frame: BinaryFrame) {
        match frame {
            BinaryFrame::Audio(chunk) if self.player_open => {
                // An unavailable client discards audio but keeps processing
                // the stream lifecycle; chunks may have been sent before the
                // server received the availability update.
                if !self.reported.lock().available {
                    log::trace!("discarding player audio while unavailable");
                    return;
                }
                if let Err(error) = self.player.audio(chunk) {
                    Self::producer_error(error, "Player", &mut self.player_open);
                }
            }
            BinaryFrame::Artwork(chunk) if self.artwork_open => {
                if let Err(error) = self.artwork.data(chunk) {
                    Self::producer_error(error, "Artwork", &mut self.artwork_open);
                }
            }
            BinaryFrame::Visualizer(chunk) if self.visualizer_open => {
                if let Err(error) = self.visualizer.data(chunk) {
                    Self::producer_error(error, "Visualizer", &mut self.visualizer_open);
                }
            }
            _ => {}
        }
    }

    fn forward_message(&mut self, message: Message) {
        if self.messages_open && self.messages.send(message).is_err() {
            self.messages_open = false;
            log::debug!("Message receiver closed; disabling message destination");
        }
    }

    pub(crate) fn dispatch_message(&mut self, message: Message) {
        match message {
            Message::StreamStart(start) => {
                if let Some(config) = start.player {
                    if self.player_open {
                        if let Err(error) = self.player.start(config) {
                            Self::producer_error(error, "Player", &mut self.player_open);
                        }
                    }
                }
                if let Some(config) = start.artwork {
                    if self.artwork_open {
                        if let Err(error) = self.artwork.start(config) {
                            Self::producer_error(error, "Artwork", &mut self.artwork_open);
                        }
                    }
                }
                if let Some(config) = start.visualizer {
                    if self.visualizer_open {
                        if let Err(error) = self.visualizer.start(config) {
                            Self::producer_error(error, "Visualizer", &mut self.visualizer_open);
                        }
                    }
                }
            }
            Message::StreamClear(clear) => {
                let explicit_artwork = clear
                    .roles
                    .as_deref()
                    .is_some_and(|roles| roles.iter().any(|role| role == ROLE_ARTWORK));
                if explicit_artwork {
                    log::debug!("Ignoring explicit artwork clear; artwork has no clear operation");
                }
                for role in role_targets(clear.roles.as_deref()) {
                    match role {
                        Role::Player if self.player_open => {
                            if let Err(error) = self.player.clear() {
                                Self::producer_error(error, "Player", &mut self.player_open);
                            }
                        }
                        Role::Visualizer if self.visualizer_open => {
                            if let Err(error) = self.visualizer.clear() {
                                Self::producer_error(
                                    error,
                                    "Visualizer",
                                    &mut self.visualizer_open,
                                );
                            }
                        }
                        Role::Artwork => {}
                        Role::Player | Role::Visualizer => {}
                    }
                }
            }
            Message::StreamEnd(end) => {
                for role in role_targets(end.roles.as_deref()) {
                    match role {
                        Role::Player if self.player_open => {
                            if let Err(error) = self.player.end() {
                                Self::producer_error(error, "Player", &mut self.player_open);
                            }
                        }
                        Role::Artwork if self.artwork_open => {
                            if let Err(error) = self.artwork.end() {
                                Self::producer_error(error, "Artwork", &mut self.artwork_open);
                            }
                        }
                        Role::Visualizer if self.visualizer_open => {
                            if let Err(error) = self.visualizer.end() {
                                Self::producer_error(
                                    error,
                                    "Visualizer",
                                    &mut self.visualizer_open,
                                );
                            }
                        }
                        Role::Player | Role::Artwork | Role::Visualizer => {}
                    }
                }
            }
            Message::ServerCommand(command) => {
                let Some(player) = command.player else {
                    self.forward_message(Message::ServerCommand(command));
                    return;
                };
                let valid = match player.command {
                    PlayerCommandType::Volume if player.volume.is_some() => true,
                    PlayerCommandType::Mute if player.mute.is_some() => true,
                    PlayerCommandType::SetOutputDelay if player.output_delay_ms.is_some() => true,
                    _ => false,
                };
                let required = match player.command {
                    PlayerCommandType::Volume => Some(PlayerStateCommand::Volume),
                    PlayerCommandType::Mute => Some(PlayerStateCommand::Mute),
                    PlayerCommandType::SetOutputDelay => Some(PlayerStateCommand::SetOutputDelay),
                    PlayerCommandType::Unknown => None,
                };
                // Commands absent from the latest reported supported_commands
                // are ignored rather than applied or forwarded.
                let capable = valid
                    && required.is_some_and(|required| {
                        self.reported.lock().supported_commands.contains(&required)
                    });
                if valid && !capable {
                    log::debug!(
                        "ignoring player command {:?}: not in the reported supported_commands",
                        player.command
                    );
                }
                if capable {
                    match player.command {
                        PlayerCommandType::Volume => self.player.set_volume(player.volume.unwrap()),
                        PlayerCommandType::Mute => self.player.set_mute(player.mute.unwrap()),
                        PlayerCommandType::SetOutputDelay => self
                            .player
                            .set_output_delay(player.output_delay_ms.unwrap()),
                        _ => unreachable!(),
                    }
                } else if !valid {
                    self.forward_message(Message::ServerCommand(ServerCommand {
                        player: Some(player),
                    }));
                }
            }
            other => {
                self.forward_message(other);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{AudioBuffer, OutputError, PlayerOutput};
    use crate::protocol::client::{ArtworkChunk, AudioChunk, VisualizerChunk};
    use crate::protocol::messages::{
        PlayerCommand, StreamArtworkChannelConfig, StreamArtworkConfig, StreamEnd,
        StreamPlayerConfig, StreamVisualizerConfig,
    };
    use crate::roles::{ArtworkOutput, VisualizerOutput};
    use futures_util::FutureExt;
    use std::sync::Arc;

    #[derive(Clone, Default)]
    struct FakePlayer;
    impl PlayerOutput for FakePlayer {
        fn commit(&self, _: AudioBuffer) -> Result<(), OutputError> {
            Ok(())
        }
        fn clear(&self) -> Result<(), OutputError> {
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
    #[derive(Clone, Default)]
    struct FakeArtwork;
    impl ArtworkOutput for FakeArtwork {
        type Prepared = Vec<u8>;
        fn commit(&self, _: u8, _: Self::Prepared) -> Result<(), OutputError> {
            Ok(())
        }
        fn end(&self) -> Result<(), OutputError> {
            Ok(())
        }
    }
    #[derive(Clone, Default)]
    struct FakeVisualizer;
    impl VisualizerOutput for FakeVisualizer {
        type Prepared = Vec<u8>;
        fn commit(&self, _: Self::Prepared) -> Result<(), OutputError> {
            Ok(())
        }
        fn clear(&self) -> Result<(), OutputError> {
            Ok(())
        }
        fn end(&self) -> Result<(), OutputError> {
            Ok(())
        }
    }
    #[derive(Clone)]
    struct FailingArtwork;
    impl ArtworkOutput for FailingArtwork {
        type Prepared = Vec<u8>;
        fn commit(&self, _: u8, _: Self::Prepared) -> Result<(), OutputError> {
            Err(OutputError::Failed("artwork commit failed".into()))
        }
        fn end(&self) -> Result<(), OutputError> {
            Ok(())
        }
    }
    #[derive(Clone)]
    struct FailingVisualizer;
    impl VisualizerOutput for FailingVisualizer {
        type Prepared = Vec<u8>;
        fn commit(&self, _: Self::Prepared) -> Result<(), OutputError> {
            Err(OutputError::Failed("visualizer commit failed".into()))
        }
        fn clear(&self) -> Result<(), OutputError> {
            Ok(())
        }
        fn end(&self) -> Result<(), OutputError> {
            Ok(())
        }
    }

    fn controls() -> AppliedControls {
        AppliedControls {
            volume: 50,
            muted: false,
            output_delay_ms: 0,
        }
    }
    fn reported(available: bool, commands: Vec<PlayerStateCommand>) -> Reported {
        Arc::new(Mutex::new(ReportedState {
            available,
            supported_commands: commands,
        }))
    }
    /// Available with every command capability, matching what the existing
    /// command/audio tests assumed before capability gating existed.
    fn reported_capable() -> Reported {
        reported(
            true,
            vec![
                PlayerStateCommand::Volume,
                PlayerStateCommand::Mute,
                PlayerStateCommand::SetOutputDelay,
            ],
        )
    }
    fn audio(timestamp: i64, data: &[u8]) -> AudioChunk {
        AudioChunk {
            timestamp,
            send_ahead: 500,
            data: Arc::from(data),
        }
    }
    fn artwork(channel: u8, timestamp: i64, data: &[u8]) -> ArtworkChunk {
        ArtworkChunk {
            channel,
            timestamp,
            data: Arc::from(data),
        }
    }
    fn visualizer(timestamp: i64, data: &[u8]) -> VisualizerChunk {
        VisualizerChunk {
            type_id: 16,
            timestamp,
            data: Arc::from(data),
        }
    }
    fn session_player_config(codec: &str) -> StreamPlayerConfig {
        StreamPlayerConfig {
            codec: codec.into(),
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            codec_header: None,
        }
    }
    fn artwork_config() -> StreamArtworkConfig {
        StreamArtworkConfig {
            channels: vec![StreamArtworkChannelConfig {
                source: crate::protocol::messages::ArtworkSource::Album,
                format: Some(crate::protocol::messages::ImageFormat::Png),
                width: Some(10),
                height: Some(10),
            }],
        }
    }
    fn visualizer_config() -> StreamVisualizerConfig {
        StreamVisualizerConfig {
            types: vec![crate::protocol::messages::VisualizerDataType::Loudness],
            rate_max: 10,
            tracks_downbeats: None,
            spectrum: None,
        }
    }

    #[tokio::test]
    async fn receive_sinks_preserve_encoded_audio_and_config_fifo() {
        let (mut sinks, receiver, _, _, _) = ReceiveSinks::channel(controls(), reported_capable());
        let mut session = receiver.attach(FakePlayer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: None,
            visualizer: None,
        }));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(1, &[1, 2, 3])));
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("opus")),
            artwork: None,
            visualizer: None,
        }));
        assert!(
            matches!(session.recv().await, Some(crate::audio::PlayerEvent::Start(c)) if c.codec == "pcm")
        );
        assert!(
            matches!(session.recv().await, Some(crate::audio::PlayerEvent::Audio(w)) if w.timestamp() == 1 && w.data() == [1, 2, 3])
        );
        assert!(
            matches!(session.recv().await, Some(crate::audio::PlayerEvent::Start(c)) if c.codec == "opus")
        );
    }

    #[tokio::test]
    async fn receive_sinks_clear_is_urgent_and_valid_command_is_not_forwarded() {
        let (mut sinks, receiver, _, _, mut messages) =
            ReceiveSinks::channel(controls(), reported_capable());
        let mut session = receiver.attach(FakePlayer);
        sinks.dispatch_binary(BinaryFrame::Audio(audio(1, &[9])));
        sinks.dispatch_message(Message::StreamClear(StreamClear {
            server_transmitted: 1_000,
            roles: Some(vec!["player".into()]),
        }));
        let mut controls_rx = session.controls();
        sinks.dispatch_message(Message::ServerCommand(ServerCommand {
            player: Some(PlayerCommand {
                command: PlayerCommandType::Volume,
                volume: Some(80),
                mute: Some(true),
                output_delay_ms: Some(99),
            }),
        }));
        assert!(messages.try_recv().is_err());
        assert!(matches!(
            session.recv().await,
            Some(crate::audio::PlayerEvent::Clear)
        ));
        assert!(session.recv().now_or_never().is_none());
        controls_rx.changed().await.unwrap();
        assert_eq!(controls_rx.borrow().volume, 80);
    }

    #[tokio::test]
    async fn receive_sinks_keep_stream_audio_across_release_and_reinstall() {
        let (mut sinks, receiver, _, _, _) = ReceiveSinks::channel(controls(), reported_capable());
        let mut session = receiver.attach_empty::<crate::audio::PlaybackControl>();
        let format = crate::audio::AudioFormat {
            codec: crate::audio::Codec::Pcm,
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            codec_header: None,
        };
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: None,
            visualizer: None,
        }));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(1, &[1])));
        assert!(matches!(
            session.recv().await,
            Some(crate::audio::PlayerEvent::Start(_))
        ));
        session.release_output().unwrap();
        sinks.dispatch_binary(BinaryFrame::Audio(audio(2, &[2])));
        session
            .install(crate::audio::synced_player::SyncedPlayer::control_for_test(
                format.clone(),
            ))
            .unwrap();
        for timestamp in [1, 2] {
            let Some(crate::audio::PlayerEvent::Audio(work)) = session.recv().await else {
                panic!("expected audio {timestamp}")
            };
            assert_eq!(work.timestamp(), timestamp);
            assert_eq!(
                work.commit(crate::audio::AudioBuffer {
                    timestamp,
                    samples: std::sync::Arc::from(vec![0, 0]),
                    format: format.clone(),
                }),
                Ok(())
            );
        }
    }

    #[tokio::test]
    async fn receive_sinks_keep_artwork_and_visualizer_independent() {
        let (mut sinks, _, artwork_receiver, visualizer_receiver, _) =
            ReceiveSinks::channel(controls(), reported_capable());
        let mut artwork_session = artwork_receiver.attach(FakeArtwork);
        let mut visualizer_session = visualizer_receiver.attach(FakeVisualizer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: None,
            artwork: Some(artwork_config()),
            visualizer: Some(visualizer_config()),
        }));
        sinks.dispatch_binary(BinaryFrame::Artwork(artwork(2, 3, &[4, 5])));
        sinks.dispatch_binary(BinaryFrame::Visualizer(visualizer(6, &[7, 8])));
        assert!(matches!(
            artwork_session.recv().await,
            Some(crate::roles::ArtworkEvent::Start(_))
        ));
        assert!(
            matches!(artwork_session.recv().await, Some(crate::roles::ArtworkEvent::Data(w)) if w.channel() == 2 && w.data() == [4, 5])
        );
        assert!(matches!(
            visualizer_session.recv().await,
            Some(crate::roles::VisualizerEvent::Start(_))
        ));
        assert!(
            matches!(visualizer_session.recv().await, Some(crate::roles::VisualizerEvent::Data(w)) if w.timestamp() == 6 && w.data() == [7, 8])
        );
        sinks.close();
        assert!(artwork_session.recv().await.is_none());
        assert!(visualizer_session.recv().await.is_none());
    }

    #[tokio::test]
    async fn receive_sinks_disables_only_failed_artwork_role() {
        let (mut sinks, player_receiver, artwork_receiver, visualizer_receiver, mut messages) =
            ReceiveSinks::channel(controls(), reported_capable());
        let mut player = player_receiver.attach(FakePlayer);
        let mut artwork = artwork_receiver.attach(FailingArtwork);
        let mut visualizer = visualizer_receiver.attach(FakeVisualizer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: Some(artwork_config()),
            visualizer: Some(visualizer_config()),
        }));
        sinks.dispatch_binary(BinaryFrame::Artwork(super::tests::artwork(1, 1, &[1])));
        assert!(matches!(
            artwork.recv().await,
            Some(crate::roles::ArtworkEvent::Start(_))
        ));
        let crate::roles::ArtworkEvent::Data(work) = artwork.recv().await.unwrap() else {
            panic!()
        };
        assert_eq!(
            work.commit(Vec::new()),
            Err(crate::audio::CommitRejected::Output(OutputError::Failed(
                "artwork commit failed".into()
            )))
        );
        assert!(matches!(
            *artwork.status().borrow(),
            crate::roles::RoleStatus::Failed(OutputError::Failed(ref message)) if message == "artwork commit failed"
        ));

        sinks.dispatch_binary(BinaryFrame::Artwork(super::tests::artwork(1, 2, &[2])));
        sinks.dispatch_binary(BinaryFrame::Visualizer(super::tests::visualizer(3, &[3])));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(4, &[4, 5])));
        sinks.dispatch_message(Message::ServerCommand(ServerCommand { player: None }));
        assert!(!sinks.artwork_open);
        assert!(sinks.visualizer_open);
        assert!(sinks.player_open);

        assert!(matches!(
            visualizer.recv().await,
            Some(crate::roles::VisualizerEvent::Start(_))
        ));
        assert!(matches!(
            visualizer.recv().await,
            Some(crate::roles::VisualizerEvent::Data(_))
        ));
        assert!(matches!(
            player.recv().await,
            Some(crate::audio::PlayerEvent::Start(_))
        ));
        let crate::audio::PlayerEvent::Audio(work) = player.recv().await.unwrap() else {
            panic!()
        };
        work.commit(crate::audio::AudioBuffer {
            timestamp: 4,
            samples: Arc::from(vec![0, 0]),
            format: crate::audio::AudioFormat {
                codec: crate::audio::Codec::Pcm,
                sample_rate: 48_000,
                channels: 2,
                bit_depth: 16,
                codec_header: None,
            },
        })
        .unwrap();
        assert!(matches!(
            messages.recv().await,
            Some(Message::ServerCommand(ServerCommand { player: None }))
        ));
        artwork.shutdown().await;
        visualizer.shutdown().await;
        player.shutdown().await;
    }

    #[tokio::test]
    async fn receive_sinks_disables_only_failed_visualizer_role() {
        let (mut sinks, player_receiver, artwork_receiver, visualizer_receiver, mut messages) =
            ReceiveSinks::channel(controls(), reported_capable());
        let mut player = player_receiver.attach(FakePlayer);
        let mut artwork = artwork_receiver.attach(FakeArtwork);
        let mut visualizer = visualizer_receiver.attach(FailingVisualizer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: Some(artwork_config()),
            visualizer: Some(visualizer_config()),
        }));
        sinks.dispatch_binary(BinaryFrame::Visualizer(super::tests::visualizer(1, &[1])));
        assert!(matches!(
            visualizer.recv().await,
            Some(crate::roles::VisualizerEvent::Start(_))
        ));
        let crate::roles::VisualizerEvent::Data(work) = visualizer.recv().await.unwrap() else {
            panic!()
        };
        assert_eq!(
            work.commit(Vec::new()),
            Err(crate::audio::CommitRejected::Output(OutputError::Failed(
                "visualizer commit failed".into()
            )))
        );
        assert!(matches!(
            *visualizer.status().borrow(),
            crate::roles::RoleStatus::Failed(OutputError::Failed(ref message)) if message == "visualizer commit failed"
        ));

        sinks.dispatch_binary(BinaryFrame::Visualizer(super::tests::visualizer(1, &[2])));
        sinks.dispatch_binary(BinaryFrame::Artwork(super::tests::artwork(2, 3, &[3])));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(4, &[4, 5])));
        sinks.dispatch_message(Message::ServerCommand(ServerCommand { player: None }));
        assert!(!sinks.visualizer_open);
        assert!(sinks.artwork_open);
        assert!(sinks.player_open);

        assert!(matches!(
            artwork.recv().await,
            Some(crate::roles::ArtworkEvent::Start(_))
        ));
        assert!(matches!(
            artwork.recv().await,
            Some(crate::roles::ArtworkEvent::Data(_))
        ));
        assert!(matches!(
            player.recv().await,
            Some(crate::audio::PlayerEvent::Start(_))
        ));
        let crate::audio::PlayerEvent::Audio(work) = player.recv().await.unwrap() else {
            panic!()
        };
        work.commit(crate::audio::AudioBuffer {
            timestamp: 4,
            samples: Arc::from(vec![0, 0]),
            format: crate::audio::AudioFormat {
                codec: crate::audio::Codec::Pcm,
                sample_rate: 48_000,
                channels: 2,
                bit_depth: 16,
                codec_header: None,
            },
        })
        .unwrap();
        assert!(matches!(
            messages.recv().await,
            Some(Message::ServerCommand(ServerCommand { player: None }))
        ));
        artwork.shutdown().await;
        visualizer.shutdown().await;
        player.shutdown().await;
    }

    #[tokio::test]
    async fn receive_sinks_forward_fallback_messages_once() {
        let (mut sinks, _, _, _, mut messages) =
            ReceiveSinks::channel(controls(), reported_capable());
        let message = Message::ServerCommand(ServerCommand { player: None });
        sinks.dispatch_message(message);
        assert!(matches!(
            messages.recv().await,
            Some(Message::ServerCommand(ServerCommand { player: None }))
        ));
        assert!(messages.try_recv().is_err());
    }

    #[tokio::test]
    async fn receive_sinks_player_backlog_does_not_block_boundaries_controls_or_fallback() {
        let (mut sinks, receiver, _, _, mut messages) =
            ReceiveSinks::channel(controls(), reported_capable());
        let mut session = receiver.attach(FakePlayer);
        let mut controls_rx = session.controls();
        for timestamp in 0..65 {
            sinks.dispatch_binary(BinaryFrame::Audio(audio(timestamp, &[timestamp as u8])));
        }
        sinks.dispatch_message(Message::StreamClear(StreamClear {
            server_transmitted: 1_000,
            roles: Some(vec!["player".into()]),
        }));
        sinks.dispatch_message(Message::ServerCommand(ServerCommand {
            player: Some(PlayerCommand {
                command: PlayerCommandType::Volume,
                volume: Some(77),
                mute: None,
                output_delay_ms: None,
            }),
        }));
        controls_rx.changed().await.unwrap();
        sinks.dispatch_message(Message::ServerCommand(ServerCommand { player: None }));

        assert!(matches!(
            session.recv().await,
            Some(crate::audio::PlayerEvent::Clear)
        ));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(65, &[65])));
        assert!(matches!(
            session.recv().await,
            Some(crate::audio::PlayerEvent::Audio(work)) if work.timestamp() == 65
        ));
        assert_eq!(session.controls().borrow().volume, 77);
        assert!(matches!(
            messages.recv().await,
            Some(Message::ServerCommand(ServerCommand { player: None }))
        ));
    }

    #[tokio::test]
    async fn dropped_artwork_does_not_suppress_player_or_visualizer_start() {
        let (mut sinks, player_receiver, artwork_receiver, visualizer_receiver, _) =
            ReceiveSinks::channel(controls(), reported_capable());
        drop(artwork_receiver);
        let mut player = player_receiver.attach(FakePlayer);
        let mut visualizer = visualizer_receiver.attach(FakeVisualizer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: Some(artwork_config()),
            visualizer: Some(visualizer_config()),
        }));
        assert!(matches!(
            player.recv().await,
            Some(crate::audio::PlayerEvent::Start(_))
        ));
        assert!(matches!(
            visualizer.recv().await,
            Some(crate::roles::VisualizerEvent::Start(_))
        ));
    }

    #[tokio::test]
    async fn dropped_messages_do_not_suppress_player_audio() {
        let (mut sinks, player_receiver, _, _, messages) =
            ReceiveSinks::channel(controls(), reported_capable());
        drop(messages);
        let mut player = player_receiver.attach(FakePlayer);
        sinks.dispatch_message(Message::ServerState(
            crate::protocol::messages::ServerState {
                metadata: None,
                controller: None,
                color: None,
            },
        ));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(9, &[1, 2])));
        assert!(matches!(
            player.recv().await,
            Some(crate::audio::PlayerEvent::Audio(work))
                if work.timestamp() == 9 && work.data() == [1, 2]
        ));
    }

    #[tokio::test]
    async fn dropped_player_does_not_suppress_artwork_or_visualizer() {
        let (mut sinks, player_receiver, artwork_receiver, visualizer_receiver, _) =
            ReceiveSinks::channel(controls(), reported_capable());
        drop(player_receiver);
        let mut artwork_session = artwork_receiver.attach(FakeArtwork);
        let mut visualizer_session = visualizer_receiver.attach(FakeVisualizer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: Some(artwork_config()),
            visualizer: Some(visualizer_config()),
        }));
        sinks.dispatch_binary(BinaryFrame::Artwork(super::tests::artwork(1, 10, &[3, 4])));
        sinks.dispatch_binary(BinaryFrame::Visualizer(super::tests::visualizer(
            11,
            &[5, 6],
        )));
        assert!(matches!(
            artwork_session.recv().await,
            Some(crate::roles::ArtworkEvent::Start(_))
        ));
        assert!(matches!(
            artwork_session.recv().await,
            Some(crate::roles::ArtworkEvent::Data(work))
                if work.channel() == 1 && work.timestamp() == 10 && work.data() == [3, 4]
        ));
        assert!(matches!(
            visualizer_session.recv().await,
            Some(crate::roles::VisualizerEvent::Start(_))
        ));
        assert!(matches!(
            visualizer_session.recv().await,
            Some(crate::roles::VisualizerEvent::Data(work))
                if work.timestamp() == 11 && work.data() == [5, 6]
        ));
    }

    #[test]
    fn targets_default_and_filter_unknown_names() {
        assert_eq!(
            role_targets(None),
            vec![Role::Player, Role::Artwork, Role::Visualizer]
        );
        assert_eq!(
            role_targets(Some(&["player".into(), "unknown".into(), "player".into()])),
            vec![Role::Player]
        );
        assert!(role_targets(Some(&[])).is_empty());
    }

    fn volume_command(volume: u8) -> Message {
        Message::ServerCommand(ServerCommand {
            player: Some(PlayerCommand {
                command: PlayerCommandType::Volume,
                volume: Some(volume),
                mute: None,
                output_delay_ms: None,
            }),
        })
    }

    #[tokio::test]
    async fn unsupported_player_command_is_ignored_not_applied_or_forwarded() {
        let (mut sinks, receiver, _, _, mut messages) =
            ReceiveSinks::channel(controls(), reported(true, vec![]));
        let session = receiver.attach(FakePlayer);
        let controls_rx = session.controls();
        sinks.dispatch_message(volume_command(80));
        assert_eq!(
            controls_rx.borrow().volume,
            50,
            "unsupported command must not change controls"
        );
        assert!(
            messages.try_recv().is_err(),
            "unsupported command is ignored, not forwarded"
        );
    }

    #[tokio::test]
    async fn command_capability_follows_the_latest_reported_state() {
        let reported = reported(true, vec![PlayerStateCommand::Volume]);
        let (mut sinks, receiver, _, _, _) =
            ReceiveSinks::channel(controls(), Arc::clone(&reported));
        let session = receiver.attach(FakePlayer);
        let mut controls_rx = session.controls();
        sinks.dispatch_message(volume_command(80));
        controls_rx.changed().await.unwrap();
        assert_eq!(controls_rx.borrow().volume, 80);

        // Removing the capability stops honoring the command immediately.
        reported.lock().supported_commands = vec![];
        sinks.dispatch_message(volume_command(60));
        assert_eq!(controls_rx.borrow().volume, 80);

        // Re-adding it honors the command again.
        reported.lock().supported_commands = vec![PlayerStateCommand::Volume];
        sinks.dispatch_message(volume_command(60));
        controls_rx.changed().await.unwrap();
        assert_eq!(controls_rx.borrow().volume, 60);
    }

    #[tokio::test]
    async fn unavailable_client_discards_audio_but_processes_stream_lifecycle() {
        let (mut sinks, receiver, _, _, _) =
            ReceiveSinks::channel(controls(), reported(false, vec![]));
        let mut session = receiver.attach(FakePlayer);
        sinks.dispatch_message(Message::StreamStart(StreamStart {
            server_transmitted: 1_000,
            player: Some(session_player_config("pcm")),
            artwork: None,
            visualizer: None,
        }));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(1, &[1, 2])));
        sinks.dispatch_message(Message::StreamClear(StreamClear {
            server_transmitted: 1_000,
            roles: Some(vec!["player".into()]),
        }));
        sinks.dispatch_binary(BinaryFrame::Audio(audio(2, &[3, 4])));
        sinks.dispatch_message(Message::StreamEnd(StreamEnd {
            roles: Some(vec!["player".into()]),
        }));
        assert!(matches!(
            session.recv().await,
            Some(crate::audio::PlayerEvent::Start(_))
        ));
        assert!(
            matches!(session.recv().await, Some(crate::audio::PlayerEvent::Clear)),
            "stream/clear must be processed while unavailable"
        );
        assert!(
            matches!(session.recv().await, Some(crate::audio::PlayerEvent::End)),
            "stream/end must be processed while unavailable"
        );
        assert!(
            session.recv().now_or_never().is_none(),
            "audio received while unavailable must be discarded"
        );
    }

    #[tokio::test]
    async fn reported_state_note_written_tracks_availability_and_capabilities() {
        let reported = reported(true, vec![]);
        let mut state = ClientState {
            available: false,
            player: None,
            artwork: None,
        };
        reported.lock().note_written(&state);
        assert!(!reported.lock().available);
        assert!(reported.lock().supported_commands.is_empty());

        // A message without a player object leaves capabilities unchanged.
        reported.lock().supported_commands = vec![PlayerStateCommand::Volume];
        reported.lock().note_written(&state);
        assert_eq!(
            reported.lock().supported_commands,
            vec![PlayerStateCommand::Volume]
        );

        state.player = Some(crate::protocol::messages::PlayerState {
            supported_commands: vec![PlayerStateCommand::Mute],
            ..Default::default()
        });
        reported.lock().note_written(&state);
        assert_eq!(
            reported.lock().supported_commands,
            vec![PlayerStateCommand::Mute]
        );
    }
}
