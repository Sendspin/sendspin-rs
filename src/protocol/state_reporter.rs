use super::client::WriteCommand;
use crate::audio::AppliedControls;
use crate::error::Error;
use crate::protocol::messages::{
    ClientState, ClientStateUpdate, FormatUpdate, Message, PlayerState, PlayerStateUpdate,
};
use tokio::sync::{mpsc, oneshot, watch};

pub(crate) enum Command {
    State {
        update: ClientStateUpdate,
        boundary_applied_controls: AppliedControls,
        ack: oneshot::Sender<Result<(), Error>>,
    },
    Enter {
        ack: oneshot::Sender<Result<(), Error>>,
    },
    Exit {
        player: Option<PlayerStateUpdate>,
        controls: AppliedControls,
        ack: oneshot::Sender<Result<(), Error>>,
    },
}

pub(crate) struct Config {
    pub commands: mpsc::UnboundedReceiver<Command>,
    pub controls: watch::Receiver<AppliedControls>,
    pub initial: ClientState,
    pub output: mpsc::UnboundedSender<WriteCommand>,
}

fn apply_controls(base: &mut PlayerState, controls: &AppliedControls) {
    if base.volume.is_some() {
        base.volume = Some(controls.volume);
    }
    if base.muted.is_some() {
        base.muted = Some(controls.muted);
    }
    base.output_delay_ms = controls.static_delay_ms;
}

/// Merge a partial player update into the retained complete snapshot.
/// Fields absent from the patch keep their last reported values.
fn merge(base: &mut PlayerState, patch: PlayerStateUpdate) {
    if let Some(volume) = patch.volume {
        base.volume = Some(volume);
    }
    if let Some(muted) = patch.muted {
        base.muted = Some(muted);
    }
    if let Some(output_delay_ms) = patch.output_delay_ms {
        base.output_delay_ms = output_delay_ms;
    }
    if let Some(required_lead_time_ms) = patch.required_lead_time_ms {
        base.required_lead_time_ms = required_lead_time_ms;
    }
    if let Some(min_buffer_ms) = patch.min_buffer_ms {
        base.min_buffer_ms = min_buffer_ms;
    }
    if let Some(supported_commands) = patch.supported_commands {
        base.supported_commands = supported_commands;
    }
    if let Some(format) = patch.format {
        base.format = match format {
            FormatUpdate::Set(format) => Some(format),
            FormatUpdate::Clear => None,
        };
    }
}

fn synchronize_player(
    player: &mut PlayerState,
    boundary: &AppliedControls,
    patch: Option<PlayerStateUpdate>,
) {
    apply_controls(player, boundary);
    if let Some(patch) = patch {
        merge(player, patch);
    }
}

/// Merge a partial client update into the retained complete snapshot.
/// The retained availability and each included role object keep their last
/// reported values when the update leaves them out.
pub(crate) fn apply_update(state: &mut ClientState, update: ClientStateUpdate) {
    if let Some(available) = update.available {
        state.available = available;
    }
    if let Some(patch) = update.player {
        merge(state.player.get_or_insert_with(PlayerState::default), patch);
    }
    if update.artwork.is_some() {
        state.artwork = update.artwork;
    }
}

/// Fold a transmitted `client/state` into the retained snapshot: availability
/// and each included role object replace what was last reported, while
/// omitted role objects leave the retained state unchanged.
pub(crate) fn note_sent(retained: &mut ClientState, sent: &ClientState) {
    retained.available = sent.available;
    if sent.player.is_some() {
        retained.player.clone_from(&sent.player);
    }
    if sent.artwork.is_some() {
        retained.artwork.clone_from(&sent.artwork);
    }
}

async fn send(output: &mpsc::UnboundedSender<WriteCommand>, message: Message) -> Result<(), Error> {
    let (ack, result) = oneshot::channel();
    output
        .send(WriteCommand::Send {
            msg: Box::new(message),
            ack,
        })
        .map_err(|_| Error::WebSocket("connection closed".to_string()))?;
    result
        .await
        .map_err(|_| Error::WebSocket("connection closed".to_string()))?
}

async fn reconcile_post_state(
    output: &mpsc::UnboundedSender<WriteCommand>,
    controls: &watch::Receiver<AppliedControls>,
    available: bool,
    player: &mut PlayerState,
    last_controls: &mut AppliedControls,
    boundary: &AppliedControls,
) -> Result<(), Error> {
    let current = controls.borrow().clone();
    if current == *boundary {
        return Ok(());
    }
    *last_controls = current.clone();
    apply_controls(player, &current);
    send(
        output,
        Message::ClientState(ClientState {
            available,
            artwork: None,
            player: Some(player.clone()),
        }),
    )
    .await
}

pub(crate) async fn run(mut config: Config) {
    let mut player = config.initial.player.clone().unwrap_or_default();
    let mut available = config.initial.available;
    let mut last_controls = config.initial.player.as_ref().map_or_else(
        || config.controls.borrow().clone(),
        |initial| AppliedControls {
            volume: initial.volume.unwrap_or(100),
            muted: initial.muted.unwrap_or(false),
            static_delay_ms: initial.output_delay_ms,
        },
    );
    let current = config.controls.borrow().clone();
    if current != last_controls && available {
        last_controls = current.clone();
        apply_controls(&mut player, &current);
        if send(
            &config.output,
            Message::ClientState(ClientState {
                available,
                artwork: None,
                player: Some(player.clone()),
            }),
        )
        .await
        .is_err()
        {
            return;
        }
    }
    loop {
        tokio::select! {
            changed = config.controls.changed(), if available => {
                if changed.is_err() { break; }
                let controls = config.controls.borrow().clone();
                if controls == last_controls { continue; }
                last_controls = controls.clone();
                let mut next = player.clone();
                apply_controls(&mut next, &controls);
                player = next.clone();
                if let Err(error) = send(&config.output, Message::ClientState(ClientState { artwork: None, available, player: Some(next) })).await {
                    log::debug!("Player state reporter exiting: {error}");
                    break;
                }
            }
            command = config.commands.recv() => {
                let Some(command) = command else { break; };
                match command {
                    Command::State { update, boundary_applied_controls, ack } => {
                        let post_boundary = boundary_applied_controls.clone();
                        let was_available = available;
                        if let Some(value) = update.available { available = value; }
                        let became_unavailable = was_available && !available;
                        if became_unavailable {
                            last_controls = config.controls.borrow().clone();
                            if let Some(patch) = update.player.clone() {
                                merge(&mut player, patch);
                            }
                        } else {
                            // Reconcile the retained player before publishing any state update.
                            synchronize_player(
                                &mut player,
                                &boundary_applied_controls,
                                update.player.clone(),
                            );
                            last_controls = boundary_applied_controls;
                        }
                        let result = send(&config.output, Message::ClientState(ClientState { artwork: update.artwork,
                            available,
                            player: if became_unavailable {
                                update.player.map(|_| player.clone())
                            } else {
                                Some(player.clone())
                            },
                        })).await;
                        let reconciled = if result.is_ok() && available {
                            reconcile_post_state(
                                &config.output,
                                &config.controls,
                                available,
                                &mut player,
                                &mut last_controls,
                                &post_boundary,
                            )
                            .await
                        } else {
                            Ok(())
                        };
                        let _ = ack.send(result);
                        if reconciled.is_err() {
                            break;
                        }
                    }
                    Command::Enter { ack } => {
                        available = false;
                        let result = send(&config.output, Message::ClientState(ClientState { artwork: None, available: false, player: None })).await;
                        let _ = ack.send(result);
                    }
                    Command::Exit { player: patch, controls: boundary, ack } => {
                        available = true;
                        synchronize_player(&mut player, &boundary, patch);
                        last_controls = boundary.clone();
                        let result = send(&config.output, Message::ClientState(ClientState { artwork: None, available: true, player: Some(player.clone()) })).await;
                        let reconciled = if result.is_ok() {
                            reconcile_post_state(
                                &config.output,
                                &config.controls,
                                available,
                                &mut player,
                                &mut last_controls,
                                &boundary,
                            )
                            .await
                        } else {
                            Ok(())
                        };
                        let _ = ack.send(result);
                        if reconciled.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::{timeout, Duration};

    fn player_patch(patch: PlayerStateUpdate) -> ClientStateUpdate {
        ClientStateUpdate {
            player: Some(patch),
            ..ClientStateUpdate::default()
        }
    }

    #[test]
    fn partial_updates_and_controls_preserve_format_preference() {
        let format = crate::protocol::messages::AudioFormatSpec {
            codec: "flac".into(),
            channels: 2,
            sample_rate: 48_000,
            bit_depth: 24,
        };
        let mut player = initial(50).player.unwrap();
        merge(
            &mut player,
            PlayerStateUpdate {
                format: Some(FormatUpdate::Set(format.clone())),
                ..Default::default()
            },
        );
        merge(
            &mut player,
            PlayerStateUpdate {
                required_lead_time_ms: Some(75),
                ..Default::default()
            },
        );
        apply_controls(&mut player, &controls(25));
        assert_eq!(player.volume, Some(25));
        assert_eq!(player.required_lead_time_ms, 75);
        assert_eq!(
            serde_json::to_value(player.format).unwrap(),
            serde_json::to_value(format).unwrap()
        );
    }

    #[test]
    fn format_update_clear_removes_retained_preference() {
        let mut player = initial(50).player.unwrap();
        merge(
            &mut player,
            PlayerStateUpdate {
                format: Some(FormatUpdate::Set(
                    crate::protocol::messages::AudioFormatSpec {
                        codec: "flac".into(),
                        channels: 2,
                        sample_rate: 48_000,
                        bit_depth: 24,
                    },
                )),
                ..Default::default()
            },
        );
        assert!(player.format.is_some());
        merge(
            &mut player,
            PlayerStateUpdate {
                format: Some(FormatUpdate::Clear),
                ..Default::default()
            },
        );
        assert!(player.format.is_none());
    }

    fn controls(volume: u8) -> AppliedControls {
        AppliedControls {
            volume,
            muted: false,
            static_delay_ms: 0,
        }
    }

    fn initial(volume: u8) -> ClientState {
        ClientState {
            artwork: None,
            available: true,
            player: Some(PlayerState {
                volume: Some(volume),
                muted: Some(false),
                output_delay_ms: 0,
                required_lead_time_ms: 0,
                min_buffer_ms: 0,
                supported_commands: Vec::new(),
                format: None,
            }),
        }
    }

    async fn read_messages(
        mut rx: mpsc::UnboundedReceiver<WriteCommand>,
        count: usize,
    ) -> Vec<String> {
        let mut result = Vec::new();
        for _ in 0..count {
            let Some(WriteCommand::Send { msg, ack }) = rx.recv().await else {
                break;
            };
            result.push(serde_json::to_string(&msg).unwrap());
            let _ = ack.send(Ok(()));
        }
        result
    }

    #[tokio::test]
    async fn startup_reconciles_applied_change_before_first_poll() {
        let (_commands, command_rx) = mpsc::unbounded_channel();
        let (_tx, controls_rx) = watch::channel(controls(80));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 1))
            .await
            .unwrap();
        assert!(messages[0].contains("80"));
        assert!(messages[0].contains("\"available\":true"));
        task.abort();
    }

    #[tokio::test]
    async fn startup_deduplicates_equal_initial_controls() {
        let (_commands, command_rx) = mpsc::unbounded_channel();
        let (_tx, controls_rx) = watch::channel(controls(50));
        let (output, mut output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        assert!(timeout(Duration::from_millis(20), output_rx.recv())
            .await
            .is_err());
        task.abort();
    }

    #[tokio::test]
    async fn unavailable_update_uses_enqueue_boundary_after_external_source() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (tx, controls_rx) = watch::channel(controls(50));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::State {
                update: ClientStateUpdate {
                    available: Some(false),
                    ..ClientStateUpdate::default()
                },
                boundary_applied_controls: controls(50),
                ack,
            })
            .unwrap();
        let mut output_rx = output_rx;
        let Some(WriteCommand::Send {
            msg: text,
            ack: writer_ack,
        }) = timeout(Duration::from_secs(1), output_rx.recv())
            .await
            .unwrap()
        else {
            panic!("missing unavailable state")
        };
        let text = serde_json::to_string(&text).unwrap();
        let message: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(message["payload"]["available"], false);
        assert!(!text.contains("\"player\""));
        let _ = writer_ack.send(Ok(()));
        let _ = result.await;
        tx.send(controls(30)).unwrap();

        let (ack, result) = oneshot::channel();
        commands
            .send(Command::Exit {
                player: None,
                controls: controls(70),
                ack,
            })
            .unwrap();
        let Some(WriteCommand::Send { msg: text, ack }) =
            timeout(Duration::from_secs(1), output_rx.recv())
                .await
                .unwrap()
        else {
            panic!("missing available exit state")
        };
        let text = serde_json::to_string(&text).unwrap();
        let _ = ack.send(Ok(()));
        let Some(WriteCommand::Send { msg: followup, ack }) =
            timeout(Duration::from_secs(1), output_rx.recv())
                .await
                .unwrap()
        else {
            panic!("missing post-exit controls")
        };
        let followup = serde_json::to_string(&followup).unwrap();
        let _ = ack.send(Ok(()));
        let _ = result.await;
        assert!(text.contains("\"available\":true"));
        assert!(text.contains("70"));
        assert!(followup.contains("30"));
        task.abort();
    }

    #[tokio::test]
    async fn returning_available_replays_change_after_boundary_before_processing() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (tx, controls_rx) = watch::channel(controls(50));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: ClientState {
                artwork: None,
                available: false,
                player: Some(PlayerState {
                    volume: Some(50),
                    ..PlayerState::default()
                }),
            },
            output,
        }));
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::State {
                update: ClientStateUpdate {
                    available: Some(true),
                    player: Some(PlayerStateUpdate {
                        volume: Some(70),
                        ..Default::default()
                    }),
                    ..ClientStateUpdate::default()
                },
                boundary_applied_controls: controls(70),
                ack,
            })
            .unwrap();
        tx.send(controls(33)).unwrap();
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 2))
            .await
            .unwrap();
        let _ = result.await;
        assert!(messages[0].contains("70"));
        assert!(messages[0].contains("\"available\":true"));
        assert!(messages[1].contains("33"));
        task.abort();
    }

    #[tokio::test]
    async fn manual_state_boundary_reconciles_controls_before_metadata_patch() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (_tx, controls_rx) = watch::channel(controls(50));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::State {
                update: ClientStateUpdate {
                    artwork: Some(
                        serde_json::from_value(serde_json::json!({
                            "channels": [{"source": "none"}]
                        }))
                        .unwrap(),
                    ),
                    player: Some(PlayerStateUpdate {
                        min_buffer_ms: Some(25),
                        ..Default::default()
                    }),
                    ..ClientStateUpdate::default()
                },
                boundary_applied_controls: controls(30),
                ack,
            })
            .unwrap();
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 1))
            .await
            .unwrap();
        let _ = result.await;
        let message: serde_json::Value = serde_json::from_str(&messages[0]).unwrap();
        assert_eq!(message["payload"]["available"], true);
        let player = &message["payload"]["player"];
        assert_eq!(player["volume"], 30);
        assert_eq!(player["min_buffer_ms"], 25);
        assert_eq!(
            message["payload"]["artwork"],
            serde_json::json!({"channels": [{"source": "none"}]})
        );
        task.abort();
    }

    #[tokio::test]
    async fn update_with_newer_controls_reports_boundary_then_followup() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (tx, controls_rx) = watch::channel(controls(50));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        // Consume the watch update first, then enqueue a command with an older boundary.
        tx.send(controls(80)).unwrap();
        let mut output_rx = output_rx;
        let Some(WriteCommand::Send {
            msg: automatic,
            ack: writer_ack,
        }) = timeout(Duration::from_secs(1), output_rx.recv())
            .await
            .unwrap()
        else {
            panic!("missing automatic state")
        };
        let automatic = serde_json::to_string(&automatic).unwrap();
        assert!(automatic.contains("80"));

        let (ack_state, result) = oneshot::channel();
        commands
            .send(Command::State {
                update: player_patch(PlayerStateUpdate {
                    min_buffer_ms: Some(40),
                    ..Default::default()
                }),
                boundary_applied_controls: controls(50),
                ack: ack_state,
            })
            .unwrap();
        let _ = writer_ack.send(Ok(()));
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 2))
            .await
            .unwrap();
        let _ = result.await;
        assert_eq!(messages.len(), 2);
        let boundary: serde_json::Value = serde_json::from_str(&messages[0]).unwrap();
        let final_state: serde_json::Value = serde_json::from_str(&messages[1]).unwrap();
        assert_eq!(boundary["payload"]["available"], true);
        assert_eq!(boundary["payload"]["player"]["volume"], 50);
        assert_eq!(boundary["payload"]["player"]["min_buffer_ms"], 40);
        assert_eq!(final_state["payload"]["available"], true);
        assert_eq!(final_state["payload"]["player"]["volume"], 80);
        assert_eq!(final_state["payload"]["player"]["min_buffer_ms"], 40);
        task.abort();
    }

    #[tokio::test]
    async fn explicit_exit_applies_latest_enqueue_controls_without_patch() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (_tx, controls_rx) = watch::channel(controls(33));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: ClientState {
                artwork: None,
                available: false,
                player: Some(PlayerState {
                    volume: Some(50),
                    muted: Some(false),
                    output_delay_ms: 0,
                    required_lead_time_ms: 0,
                    min_buffer_ms: 40,
                    supported_commands: Vec::new(),
                    format: None,
                }),
            },
            output,
        }));
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::Exit {
                player: None,
                controls: controls(33),
                ack,
            })
            .unwrap();
        let messages = timeout(Duration::from_secs(5), read_messages(output_rx, 1))
            .await
            .unwrap();
        result.await.unwrap().unwrap();
        let state: serde_json::Value = serde_json::from_str(&messages[0]).unwrap();
        assert_eq!(state["payload"]["available"], true);
        assert_eq!(state["payload"]["player"]["volume"], 33);
        assert_eq!(state["payload"]["player"]["min_buffer_ms"], 40);
        task.abort();
    }

    #[tokio::test]
    async fn available_update_applies_latest_controls_without_boundary_or_patch() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (tx, controls_rx) = watch::channel(controls(50));
        let (output, mut output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::State {
                update: ClientStateUpdate {
                    available: Some(false),
                    ..ClientStateUpdate::default()
                },
                boundary_applied_controls: controls(50),
                ack,
            })
            .unwrap();
        let Some(WriteCommand::Send {
            ack: writer_ack, ..
        }) = timeout(Duration::from_secs(1), output_rx.recv())
            .await
            .unwrap()
        else {
            panic!("missing unavailable state")
        };
        let _ = writer_ack.send(Ok(()));
        let _ = result.await;
        tx.send(controls(33)).unwrap();
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::State {
                update: ClientStateUpdate {
                    available: Some(true),
                    ..ClientStateUpdate::default()
                },
                boundary_applied_controls: controls(33),
                ack,
            })
            .unwrap();
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 1))
            .await
            .unwrap();
        let _ = result.await;
        assert!(messages[0].contains("33"));
        task.abort();
    }

    #[tokio::test]
    async fn exit_reconciles_change_after_enqueue_boundary() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        let (tx, controls_rx) = watch::channel(controls(50));
        let (output, output_rx) = mpsc::unbounded_channel();
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        let (ack, result) = oneshot::channel();
        commands
            .send(Command::Exit {
                player: None,
                controls: controls(50),
                ack,
            })
            .unwrap();
        tx.send(controls(33)).unwrap();
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 2))
            .await
            .unwrap();
        let _ = result.await;
        assert!(messages
            .iter()
            .any(|message| message.contains("\"available\":true")));
        assert!(messages.iter().any(|message| message.contains("33")));
        task.abort();
    }

    #[tokio::test]
    async fn availability_round_trip_reports_change_consumed_before_unavailable() {
        let (commands, command_rx) = mpsc::unbounded_channel();
        // The commands carry the older 50 while 33 is already reported, as concurrent senders can cause.
        let (_tx, controls_rx) = watch::channel(controls(33));
        let (output, output_rx) = mpsc::unbounded_channel();
        let mut results = Vec::new();
        for available in [false, true] {
            let (ack, result) = oneshot::channel();
            commands
                .send(Command::State {
                    update: ClientStateUpdate {
                        available: Some(available),
                        ..ClientStateUpdate::default()
                    },
                    boundary_applied_controls: controls(50),
                    ack,
                })
                .unwrap();
            results.push(result);
        }
        let task = tokio::spawn(run(Config {
            commands: command_rx,
            controls: controls_rx,
            initial: initial(50),
            output,
        }));
        let messages = timeout(Duration::from_secs(1), read_messages(output_rx, 4))
            .await
            .unwrap();
        assert!(messages[0].contains("33"));
        assert!(messages[1].contains("\"available\":false"));
        assert!(messages[2].contains("\"available\":true"));
        assert!(messages[3].contains("33"));
        for result in results {
            result.await.unwrap().unwrap();
        }
        task.abort();
    }
}
