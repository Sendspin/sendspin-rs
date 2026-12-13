// ABOUTME: Typed server/state scheduler: per-role current + at most one pending.
// ABOUTME: Metadata and color schedule on their timestamp; controller applies immediately.

use crate::protocol::messages::{ColorState, ControllerState, MetadataState, ServerState};

#[doc = "Latest library-applied role snapshots, independent of raw message consumption."]
#[doc = "Future updates are excluded until due. Role removal clears that role; termination resets all roles and closes the watch."]
#[doc = "Watches retain only the latest snapshot: slow subscribers may miss intermediate snapshots."]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct AppliedServerState {
    #[doc = "Currently applied metadata snapshot."]
    pub metadata: Option<MetadataState>,
    #[doc = "Currently applied color snapshot."]
    pub color: Option<ColorState>,
    #[doc = "Currently applied controller snapshot (always immediate)."]
    pub controller: Option<ControllerState>,
}

/// A role object whose translated timestamp is still in the future.
///
/// The server cancels a scheduled update by resending the current state with
/// a past or present timestamp; a new future-timestamped object replaces the
/// held one rather than queueing behind it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingUpdate<T> {
    /// The role object to apply once its timestamp is reached.
    pub state: T,
    /// Raw server-clock microseconds at which the update takes effect.
    pub at_server_micros: i64,
    /// The same instant on the local clock (time-filter estimate at ingest).
    pub at_local_micros: i64,
}

/// Role objects whose `timestamp` supports scheduled application
/// (`metadata`, `color`).
pub trait ServerTimestamped {
    /// Server-clock microseconds at which the object takes effect.
    fn server_timestamp(&self) -> i64;
}

impl ServerTimestamped for MetadataState {
    fn server_timestamp(&self) -> i64 {
        self.timestamp
    }
}

impl ServerTimestamped for ColorState {
    fn server_timestamp(&self) -> i64 {
        self.timestamp
    }
}

/// How an ingested role object was classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IngestOutcome {
    /// Translated timestamp is in the past or present: applied as the current
    /// state (the spec's cancel path when a pending update was held).
    Applied {
        /// Whether a held scheduled update was discarded by this apply.
        discarded_pending: bool,
    },
    /// Translated timestamp is in the future: stored as the pending update.
    Scheduled {
        /// Whether this update replaced a previously held pending one.
        replaced_pending: bool,
    },
}

/// Per-role "current state plus at most one pending update" slot.
///
/// The current state is the most recently applied object — what the client
/// displays. Pending updates never stack: a newer future-timestamped object
/// replaces the held one.
#[derive(Debug)]
pub struct ScheduledRoleState<T> {
    current: Option<T>,
    pending: Option<PendingUpdate<T>>,
}

impl<T> Default for ScheduledRoleState<T> {
    fn default() -> Self {
        Self {
            current: None,
            pending: None,
        }
    }
}

impl<T> ScheduledRoleState<T> {
    /// The most recently applied role object, if any.
    pub fn current(&self) -> Option<&T> {
        self.current.as_ref()
    }

    /// The held scheduled update, if any. Exposed so clients MAY show it
    /// early (e.g. a coming-up display).
    pub fn pending(&self) -> Option<&PendingUpdate<T>> {
        self.pending.as_ref()
    }

    /// Drop both slots — used on role removal or reconnect.
    pub fn clear(&mut self) {
        self.current = None;
        self.pending = None;
    }
}

impl<T: Clone> ScheduledRoleState<T> {
    /// Promote the pending update once its local fire time is reached.
    /// Returns the newly applied state, if any.
    pub fn advance(&mut self, now_local_micros: i64) -> Option<T> {
        if self
            .pending
            .as_ref()
            .is_some_and(|p| p.at_local_micros <= now_local_micros)
        {
            let state = self.pending.take().expect("pending checked").state;
            self.current = Some(state.clone());
            return Some(state);
        }
        None
    }
}

impl<T: ServerTimestamped> ScheduledRoleState<T> {
    /// Classify and store a received role object.
    ///
    /// `to_local_micros` translates server-clock microseconds to the local
    /// clock — the time filter's current best estimate, without waiting for
    /// convergence. `now_local_micros` is the current local timestamp.
    pub fn ingest(
        &mut self,
        state: T,
        to_local_micros: impl FnOnce(i64) -> i64,
        now_local_micros: i64,
    ) -> IngestOutcome {
        let at_server_micros = state.server_timestamp();
        let at_local_micros = to_local_micros(at_server_micros);
        if at_local_micros <= now_local_micros {
            let discarded_pending = self.pending.take().is_some();
            self.current = Some(state);
            IngestOutcome::Applied { discarded_pending }
        } else {
            let replaced_pending = self
                .pending
                .replace(PendingUpdate {
                    state,
                    at_server_micros,
                    at_local_micros,
                })
                .is_some();
            IngestOutcome::Scheduled { replaced_pending }
        }
    }
}

/// Which roles a `server/state` ingest touched.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ServerStateEffects {
    #[doc = "Previously pending snapshots promoted before this message was ingested."]
    pub promoted: PromotedStates,
    /// How the metadata object was classified, if present.
    pub metadata: Option<IngestOutcome>,
    /// How the color object was classified, if present.
    pub color: Option<IngestOutcome>,
    /// Whether a controller object was applied (always immediately).
    pub controller_applied: bool,
}

/// Scheduled updates promoted by [`ServerStateScheduler::advance`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PromotedStates {
    /// The newly applied metadata state, if its pending update came due.
    pub metadata: Option<MetadataState>,
    /// The newly applied color state, if its pending update came due.
    pub color: Option<ColorState>,
}

impl PromotedStates {
    /// Whether any pending update was promoted.
    pub fn any(&self) -> bool {
        self.metadata.is_some() || self.color.is_some()
    }
}

/// Typed holder for `server/state` snapshots.
///
/// `metadata` and `color` each keep a current state plus at most one pending
/// scheduled update keyed on their `timestamp`; `controller` has no timestamp
/// and always applies immediately. Objects absent from a message leave their
/// slot untouched — the missing-vs-null policy is a deserialization concern
/// handled upstream of this scheduler.
#[derive(Debug, Default)]
pub struct ServerStateScheduler {
    /// Metadata role slot (track info, progress).
    pub metadata: ScheduledRoleState<MetadataState>,
    /// Color role slot (palette derived from the current audio).
    pub color: ScheduledRoleState<ColorState>,
    controller: Option<ControllerState>,
}

impl ServerStateScheduler {
    #[doc = "Clone the currently applied role snapshots, excluding pending updates."]
    pub fn applied(&self) -> AppliedServerState {
        AppliedServerState {
            metadata: self.metadata.current().cloned(),
            color: self.color.current().cloned(),
            controller: self.controller.clone(),
        }
    }

    #[doc = "Clear current and pending state for roles absent from the active role set."]
    pub(crate) fn retain_active(&mut self, activation: &crate::protocol::messages::ServerActivate) {
        if !activation.is_active("metadata@v1") {
            self.metadata.clear();
        }
        if !activation.is_active("color@v1") {
            self.color.clear();
        }
        if !activation.is_active("controller@v1") {
            self.controller = None;
        }
    }

    /// Create an empty scheduler.
    pub fn new() -> Self {
        Self::default()
    }

    /// The most recently applied controller state, if any.
    pub fn controller(&self) -> Option<&ControllerState> {
        self.controller.as_ref()
    }

    /// Apply a decoded `server/state` message. Each role slot is independent.
    ///
    /// `to_local_micros` and `now_local_micros` behave as in
    /// [`ScheduledRoleState::ingest`].
    #[doc = "Due snapshots are promoted first and returned in effects.promoted, before this message applies."]
    pub fn ingest(
        &mut self,
        state: ServerState,
        to_local_micros: impl Fn(i64) -> i64,
        now_local_micros: i64,
    ) -> ServerStateEffects {
        let mut effects = ServerStateEffects {
            promoted: self.advance(now_local_micros),
            ..ServerStateEffects::default()
        };
        if let Some(metadata) = state.metadata {
            effects.metadata = Some(self.metadata.ingest(
                metadata,
                &to_local_micros,
                now_local_micros,
            ));
        }
        if let Some(color) = state.color {
            effects.color = Some(self.color.ingest(color, &to_local_micros, now_local_micros));
        }
        if let Some(controller) = state.controller {
            self.controller = Some(controller);
            effects.controller_applied = true;
        }
        effects
    }

    /// Promote pending updates whose local fire time has been reached.
    pub fn advance(&mut self, now_local_micros: i64) -> PromotedStates {
        PromotedStates {
            metadata: self.metadata.advance(now_local_micros),
            color: self.color.advance(now_local_micros),
        }
    }

    #[doc = "Earliest local deadline across the independent pending roles, if any."]
    pub fn next_deadline_micros(&self) -> Option<i64> {
        self.metadata
            .pending()
            .into_iter()
            .map(|p| p.at_local_micros)
            .chain(self.color.pending().map(|p| p.at_local_micros))
            .min()
    }

    #[doc = "Refresh pending deadlines from retained server timestamps, then promote due states."]
    #[doc = "Call before ingest after an estimate change; already-current states are never rescheduled."]
    pub fn retranslate_pending(
        &mut self,
        to_local_micros: impl Fn(i64) -> i64,
        now_local_micros: i64,
    ) -> PromotedStates {
        if let Some(pending) = self.metadata.pending.as_mut() {
            pending.at_local_micros = to_local_micros(pending.at_server_micros);
        }
        if let Some(pending) = self.color.pending.as_mut() {
            pending.at_local_micros = to_local_micros(pending.at_server_micros);
        }
        self.advance(now_local_micros)
    }

    /// Drop all role state — used on reconnect or role deactivation.
    pub fn clear(&mut self) {
        self.metadata.clear();
        self.color.clear();
        self.controller = None;
    }
}

/// Current track position in milliseconds, extrapolated from a *current*
/// metadata state — never a pending one — per the spec formula.
///
/// `now_server_micros` is the current time on the server clock (invert the
/// time filter's server-to-local mapping). Returns `None` when the state
/// carries no `progress` object.
pub fn current_track_progress_ms(metadata: &MetadataState, now_server_micros: i64) -> Option<i64> {
    let progress = metadata.progress.as_ref()?;
    let elapsed_ms = (now_server_micros as i128 - i128::from(metadata.timestamp))
        * i128::from(progress.playback_speed)
        / 1_000_000;
    let calculated = i128::from(progress.track_progress) + elapsed_ms;
    let clamped = if progress.track_duration != 0 {
        calculated.min(i128::from(progress.track_duration)).max(0)
    } else {
        calculated.max(0)
    };
    Some(i64::try_from(clamped).unwrap_or(i64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::messages::TrackProgress;

    #[allow(deprecated)]
    fn meta(timestamp: i64, title: &str) -> MetadataState {
        MetadataState {
            timestamp,
            title: Some(title.to_string()),
            artist: None,
            album_artist: None,
            album: None,
            artwork_url: None,
            year: None,
            track: None,
            progress: None,
            repeat: None,
            shuffle: None,
        }
    }

    fn color(timestamp: i64) -> ColorState {
        ColorState {
            timestamp,
            background_dark: Some([10, 20, 30]),
            background_light: None,
            primary: None,
            accent: None,
            on_dark: None,
            on_light: None,
        }
    }

    fn controller(volume: u8) -> ControllerState {
        ControllerState {
            supported_commands: vec!["play".to_string(), "volume".to_string()],
            volume,
            muted: false,
            repeat: crate::protocol::messages::RepeatMode::Off,
            shuffle: false,
            seek_max_ms: None,
        }
    }

    fn empty_state() -> ServerState {
        ServerState {
            metadata: None,
            controller: None,
            color: None,
        }
    }

    fn ingest_json(scheduler: &mut ServerStateScheduler, payload: serde_json::Value) {
        let message = serde_json::from_value::<crate::protocol::messages::Message>(
            serde_json::json!({"type": "server/state", "payload": payload}),
        )
        .unwrap();
        let crate::protocol::messages::Message::ServerState(state) = message else {
            panic!("expected server/state");
        };
        scheduler.ingest(state, |t| t, 100);
    }

    #[test]
    fn decoded_snapshots_clear_omitted_and_null_optional_fields() {
        for optional in [
            serde_json::json!({}),
            serde_json::json!({
                "title": null, "artist": null, "progress": null
            }),
        ] {
            let mut scheduler = ServerStateScheduler::new();
            ingest_json(
                &mut scheduler,
                serde_json::json!({
                    "metadata": {"timestamp": 50, "title": "old", "artist": "artist",
                        "progress": {"track_progress": 10, "track_duration": 100, "playback_speed": 1000}},
                    "color": {"timestamp": 50, "primary": [1, 2, 3], "accent": [4, 5, 6]}
                }),
            );
            let mut metadata = optional;
            metadata["timestamp"] = serde_json::json!(100);
            ingest_json(
                &mut scheduler,
                serde_json::json!({
                    "metadata": metadata, "color": {"timestamp": 100, "accent": null}
                }),
            );
            let current = scheduler.metadata.current().unwrap();
            assert!(current.title.is_none());
            assert!(current.artist.is_none());
            assert!(current.progress.is_none());
            assert_eq!(current_track_progress_ms(current, 100), None);
            assert!(scheduler.color.current().unwrap().primary.is_none());
            assert!(scheduler.color.current().unwrap().accent.is_none());
        }
    }

    #[test]
    fn decoded_absent_or_null_roles_preserve_current_and_pending() {
        let mut scheduler = ServerStateScheduler::new();
        ingest_json(
            &mut scheduler,
            serde_json::json!({
                "metadata": {"timestamp": 50, "title": "current"},
                "color": {"timestamp": 50, "primary": [1, 2, 3]},
                "controller": {"supported_commands": [], "volume": 50,
                    "muted": false, "repeat": "off", "shuffle": false}
            }),
        );
        ingest_json(
            &mut scheduler,
            serde_json::json!({
                "metadata": {"timestamp": 200, "title": "next"},
                "color": {"timestamp": 300, "primary": [4, 5, 6]}
            }),
        );
        let metadata = scheduler.metadata.current().cloned();
        let color = scheduler.color.current().cloned();
        let controller = scheduler.controller().cloned();
        let pending_metadata = scheduler.metadata.pending().cloned();
        let pending_color = scheduler.color.pending().cloned();
        for payload in [
            serde_json::json!({}),
            serde_json::json!({
                "metadata": null, "color": null, "controller": null
            }),
        ] {
            ingest_json(&mut scheduler, payload);
            assert_eq!(scheduler.metadata.current(), metadata.as_ref());
            assert_eq!(scheduler.color.current(), color.as_ref());
            assert_eq!(scheduler.controller(), controller.as_ref());
            assert_eq!(scheduler.metadata.pending(), pending_metadata.as_ref());
            assert_eq!(scheduler.color.pending(), pending_color.as_ref());
        }
    }

    #[test]
    fn decoded_future_snapshots_clear_fields_only_when_applied() {
        let mut scheduler = ServerStateScheduler::new();
        ingest_json(
            &mut scheduler,
            serde_json::json!({
                "metadata": {"timestamp": 50, "title": "current", "progress": {
                    "track_progress": 10, "track_duration": 100, "playback_speed": 1000}},
                "color": {"timestamp": 50, "primary": [1, 2, 3]}
            }),
        );
        ingest_json(
            &mut scheduler,
            serde_json::json!({
                "metadata": {"timestamp": 200}, "color": {"timestamp": 200}
            }),
        );
        assert!(!scheduler.advance(199).any());
        assert!(scheduler.metadata.current().unwrap().title.is_some());
        assert!(scheduler.metadata.current().unwrap().progress.is_some());
        assert!(scheduler.color.current().unwrap().primary.is_some());
        let promoted = scheduler.advance(200);
        assert!(promoted.metadata.unwrap().title.is_none());
        assert!(promoted.color.unwrap().primary.is_none());
        assert!(scheduler.metadata.current().unwrap().progress.is_none());
        assert_eq!(
            current_track_progress_ms(scheduler.metadata.current().unwrap(), 200),
            None
        );
    }

    #[test]
    fn decoded_immediate_snapshots_cancel_pending_and_replace_controller() {
        let mut scheduler = ServerStateScheduler::new();
        ingest_json(
            &mut scheduler,
            serde_json::json!({
                "metadata": {"timestamp": 200, "title": "cancel me"},
                "color": {"timestamp": 200, "primary": [1, 2, 3]},
                "controller": {"supported_commands": ["seek"], "volume": 50,
                    "muted": false, "repeat": "all", "shuffle": true, "seek_max_ms": 1000}
            }),
        );
        ingest_json(
            &mut scheduler,
            serde_json::json!({
                "metadata": {"timestamp": 100}, "color": {"timestamp": 100},
                "controller": {"supported_commands": [], "volume": 30,
                    "muted": false, "repeat": "off", "shuffle": false}
            }),
        );
        assert!(scheduler.metadata.pending().is_none());
        assert!(scheduler.color.pending().is_none());
        assert!(!scheduler.advance(200).any());
        assert!(scheduler.metadata.current().unwrap().title.is_none());
        assert!(scheduler.color.current().unwrap().primary.is_none());
        assert!(scheduler.controller().unwrap().seek_max_ms.is_none());
        assert_eq!(scheduler.controller().unwrap().volume, 30);
    }

    #[test]
    fn first_clock_estimate_can_make_both_pending_roles_due() {
        let mut clock = crate::sync::ClockSync::default();
        let mut scheduler = ServerStateScheduler::new();
        scheduler.ingest(
            ServerState {
                metadata: Some(meta(1_100, "next")),
                color: Some(color(1_120)),
                controller: None,
            },
            |t| clock.server_to_client_best_estimate_micros(t),
            100,
        );
        assert_eq!(scheduler.next_deadline_micros(), Some(1_100));
        assert!(clock.update(100, 1_110, 1_110, 120));
        assert!(!clock.is_synchronized());
        let promoted =
            scheduler.retranslate_pending(|t| clock.server_to_client_best_estimate_micros(t), 120);
        assert!(promoted.metadata.is_some());
        assert!(promoted.color.is_some());
        assert_eq!(scheduler.next_deadline_micros(), None);
    }

    #[test]
    fn progress_negative_duration_follows_spec_min_then_max() {
        let metadata = meta_with_progress(0, 10, -1, 1000);
        assert_eq!(current_track_progress_ms(&metadata, 1000), Some(0));
    }

    #[test]
    fn progress_arithmetic_is_bounded_at_timestamp_extremes() {
        let metadata = meta_with_progress(i64::MIN, i64::MAX, 0, i32::MAX);
        assert_eq!(
            current_track_progress_ms(&metadata, i64::MAX),
            Some(i64::MAX)
        );
        let metadata = meta_with_progress(i64::MAX, 0, i64::MAX, i32::MAX);
        assert_eq!(current_track_progress_ms(&metadata, i64::MIN), Some(0));
    }

    #[test]
    fn deadlines_retranslate_independently_and_never_reapply_current() {
        let mut scheduler = ServerStateScheduler::new();
        scheduler.ingest(
            ServerState {
                metadata: Some(meta(200, "next")),
                color: Some(color(300)),
                controller: None,
            },
            |t| t,
            100,
        );
        assert_eq!(scheduler.next_deadline_micros(), Some(200));
        assert!(!scheduler.retranslate_pending(|t| t + 100, 100).any());
        assert_eq!(scheduler.next_deadline_micros(), Some(300));
        let promoted = scheduler.retranslate_pending(|t| t - 50, 150);
        assert!(promoted.metadata.is_some());
        assert!(promoted.color.is_none());
        assert_eq!(scheduler.color.pending().unwrap().at_server_micros, 300);
        assert_eq!(scheduler.next_deadline_micros(), Some(250));
        assert!(!scheduler.retranslate_pending(|t| t + 500, 150).any());
        assert_eq!(
            scheduler.metadata.current().unwrap().title.as_deref(),
            Some("next")
        );
        assert!(scheduler.metadata.pending().is_none());
        assert!(scheduler.advance(800).color.is_some());
        assert_eq!(scheduler.next_deadline_micros(), None);
        assert!(!scheduler.retranslate_pending(|t| t, 900).any());
    }

    #[test]
    fn overdue_states_promote_before_new_future_or_cancel_snapshot() {
        for (timestamp, now) in [(100, 200), (400, 200), (400, 250)] {
            let mut scheduler = ServerStateScheduler::new();
            scheduler.ingest(
                ServerState {
                    metadata: Some(meta(200, "due")),
                    color: Some(color(200)),
                    controller: None,
                },
                |t| t,
                100,
            );
            let effects = scheduler.ingest(
                ServerState {
                    metadata: Some(meta(timestamp, "new")),
                    ..empty_state()
                },
                |t| t,
                now,
            );
            assert_eq!(
                effects.promoted.metadata.unwrap().title.as_deref(),
                Some("due")
            );
            assert!(effects.promoted.color.is_some());
            assert_eq!(
                scheduler.metadata.current().unwrap().title.as_deref(),
                Some(if timestamp > 200 { "due" } else { "new" })
            );
            assert_eq!(
                scheduler.next_deadline_micros(),
                if timestamp > 200 { Some(400) } else { None }
            );
        }
    }

    #[test]
    fn past_timestamp_applies_immediately() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        let outcome = slot.ingest(meta(100, "a"), |t| t, 200);
        assert_eq!(
            outcome,
            IngestOutcome::Applied {
                discarded_pending: false
            }
        );
        assert_eq!(slot.current().unwrap().title.as_deref(), Some("a"));
        assert!(slot.pending().is_none());
    }

    #[test]
    fn present_timestamp_applies_immediately() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        let outcome = slot.ingest(meta(200, "a"), |t| t, 200);
        assert_eq!(
            outcome,
            IngestOutcome::Applied {
                discarded_pending: false
            }
        );
        assert_eq!(slot.current().unwrap().timestamp, 200);
    }

    #[test]
    fn future_timestamp_becomes_pending_and_keeps_current() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        slot.ingest(meta(100, "now"), |t| t, 150);
        let outcome = slot.ingest(meta(500, "next"), |t| t, 150);

        assert_eq!(
            outcome,
            IngestOutcome::Scheduled {
                replaced_pending: false
            }
        );
        assert_eq!(slot.current().unwrap().title.as_deref(), Some("now"));
        let pending = slot.pending().unwrap();
        assert_eq!(pending.state.title.as_deref(), Some("next"));
        assert_eq!(pending.at_server_micros, 500);
    }

    #[test]
    fn new_future_update_replaces_pending_without_queueing() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        slot.ingest(meta(100, "now"), |t| t, 150);
        slot.ingest(meta(500, "first pending"), |t| t, 150);
        let outcome = slot.ingest(meta(400, "earlier pending"), |t| t, 150);

        assert_eq!(
            outcome,
            IngestOutcome::Scheduled {
                replaced_pending: true
            }
        );
        assert_eq!(
            slot.pending().unwrap().state.title.as_deref(),
            Some("earlier pending")
        );
        assert_eq!(slot.pending().unwrap().at_server_micros, 400);
    }

    #[test]
    fn immediate_update_discards_held_pending() {
        // Spec cancel path: resend current state with a past/present timestamp.
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        slot.ingest(meta(100, "now"), |t| t, 150);
        slot.ingest(meta(500, "next"), |t| t, 150);
        let outcome = slot.ingest(meta(120, "still now"), |t| t, 150);

        assert_eq!(
            outcome,
            IngestOutcome::Applied {
                discarded_pending: true
            }
        );
        assert_eq!(slot.current().unwrap().title.as_deref(), Some("still now"));
        assert!(slot.pending().is_none());
    }

    #[test]
    fn ingest_translates_timestamp_before_classifying() {
        // Server clock runs 1000µs ahead of local: a server timestamp that
        // looks future on the server is already due locally.
        let mut slot = ScheduledRoleState::<ColorState>::default();
        let outcome = slot.ingest(color(1_000), |server| server - 1_000, 100);
        assert_eq!(
            outcome,
            IngestOutcome::Applied {
                discarded_pending: false
            }
        );
        assert_eq!(slot.current().unwrap().timestamp, 1_000);
    }

    #[test]
    fn advance_promotes_pending_only_at_fire_time() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        slot.ingest(meta(100, "now"), |t| t, 150);
        slot.ingest(meta(500, "next"), |t| t, 150);

        assert!(slot.advance(499).is_none());
        assert_eq!(slot.current().unwrap().title.as_deref(), Some("now"));

        let promoted = slot.advance(500).unwrap();
        assert_eq!(promoted.title.as_deref(), Some("next"));
        assert_eq!(slot.current().unwrap().title.as_deref(), Some("next"));
        assert!(slot.pending().is_none());
    }

    #[test]
    fn advance_with_no_pending_is_noop() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        assert!(slot.advance(1_000).is_none());
    }

    #[test]
    fn clear_resets_both_slots() {
        let mut slot = ScheduledRoleState::<MetadataState>::default();
        slot.ingest(meta(100, "now"), |t| t, 150);
        slot.ingest(meta(500, "next"), |t| t, 150);
        slot.clear();
        assert!(slot.current().is_none());
        assert!(slot.pending().is_none());
    }

    #[test]
    fn scheduler_roles_are_independent() {
        let mut sched = ServerStateScheduler::new();
        sched.ingest(
            ServerState {
                metadata: Some(meta(500, "pending meta")),
                ..empty_state()
            },
            |t| t,
            100,
        );
        sched.ingest(
            ServerState {
                color: Some(color(50)),
                ..empty_state()
            },
            |t| t,
            100,
        );
        sched.ingest(
            ServerState {
                controller: Some(controller(40)),
                ..empty_state()
            },
            |t| t,
            100,
        );

        assert!(sched.metadata.pending().is_some());
        assert_eq!(sched.color.current().unwrap().timestamp, 50);
        assert!(sched.color.pending().is_none());
        assert_eq!(sched.controller().unwrap().volume, 40);
    }

    #[test]
    fn absent_roles_leave_slots_untouched() {
        let mut sched = ServerStateScheduler::new();
        sched.ingest(
            ServerState {
                metadata: Some(meta(100, "a")),
                color: Some(color(100)),
                controller: Some(controller(30)),
            },
            |t| t,
            150,
        );

        let effects = sched.ingest(empty_state(), |t| t, 160);
        assert_eq!(effects, ServerStateEffects::default());
        assert_eq!(
            sched.metadata.current().unwrap().title.as_deref(),
            Some("a")
        );
        assert_eq!(sched.color.current().unwrap().timestamp, 100);
        assert_eq!(sched.controller().unwrap().volume, 30);
    }

    #[test]
    fn controller_applies_immediately_and_reports_effect() {
        let mut sched = ServerStateScheduler::new();
        let effects = sched.ingest(
            ServerState {
                controller: Some(controller(10)),
                ..empty_state()
            },
            |t| t,
            0,
        );
        assert!(effects.controller_applied);
        assert!(effects.metadata.is_none());
        assert!(effects.color.is_none());
        assert_eq!(sched.controller().unwrap().volume, 10);
    }

    #[test]
    fn scheduler_advance_promotes_each_role_independently() {
        let mut sched = ServerStateScheduler::new();
        sched.ingest(
            ServerState {
                metadata: Some(meta(1_000, "meta next")),
                color: Some(color(2_000)),
                ..empty_state()
            },
            |t| t,
            0,
        );

        let promoted = sched.advance(1_500);
        assert_eq!(
            promoted.metadata.unwrap().title.as_deref(),
            Some("meta next")
        );
        assert!(promoted.color.is_none());
        assert!(sched.color.pending().is_some());

        let promoted = sched.advance(2_000);
        assert!(promoted.metadata.is_none());
        assert!(promoted.color.is_some());
        assert!(!sched.advance(9_999).any());
    }

    #[test]
    fn scheduler_clear_drops_every_slot() {
        let mut sched = ServerStateScheduler::new();
        sched.ingest(
            ServerState {
                metadata: Some(meta(100, "a")),
                controller: Some(controller(30)),
                ..empty_state()
            },
            |t| t,
            150,
        );
        sched.clear();
        assert!(sched.metadata.current().is_none());
        assert!(sched.controller().is_none());
    }

    fn meta_with_progress(
        timestamp: i64,
        progress: i64,
        duration: i64,
        speed: i32,
    ) -> MetadataState {
        MetadataState {
            progress: Some(TrackProgress {
                track_progress: progress,
                track_duration: duration,
                playback_speed: speed,
            }),
            ..meta(timestamp, "t")
        }
    }

    #[test]
    fn track_progress_extrapolates_at_normal_speed() {
        // 1s of elapsed server time at 1x speed advances position by 1000ms.
        let m = meta_with_progress(1_000_000, 5_000, 60_000, 1_000);
        assert_eq!(current_track_progress_ms(&m, 2_000_000), Some(6_000));
    }

    #[test]
    fn track_progress_honors_playback_speed_and_pause() {
        let m = meta_with_progress(1_000_000, 5_000, 60_000, 1_500);
        assert_eq!(current_track_progress_ms(&m, 3_000_000), Some(8_000));
        let paused = meta_with_progress(1_000_000, 5_000, 60_000, 0);
        assert_eq!(current_track_progress_ms(&paused, 9_000_000), Some(5_000));
    }

    #[test]
    fn track_progress_clamps_to_duration_and_zero() {
        let m = meta_with_progress(1_000_000, 55_000, 60_000, 1_000);
        assert_eq!(current_track_progress_ms(&m, 60_000_000), Some(60_000));
        // Server timestamp in the future relative to now: negative elapsed.
        let early = meta_with_progress(5_000_000, 2_000, 60_000, 1_000);
        assert_eq!(current_track_progress_ms(&early, 1_000_000), Some(0));
    }

    #[test]
    fn track_progress_live_stream_has_no_upper_clamp() {
        let live = meta_with_progress(1_000_000, 5_000, 0, 1_000);
        assert_eq!(current_track_progress_ms(&live, 600_000_000), Some(604_000));
    }

    #[test]
    fn track_progress_absent_returns_none() {
        assert_eq!(current_track_progress_ms(&meta(0, "a"), 1_000), None);
    }
}
