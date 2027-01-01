use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::time::Duration;

/// When the agent asks an unreachable backend again, set with
/// [`Agent::set_retry_policy`](crate::Agent::set_retry_policy).
///
/// Only [`CoreError::BackendUnreachable`](crate::CoreError::BackendUnreachable) is retried, and
/// only while the reply has streamed no text, so a host never sees one start twice. The agent
/// waits before each retry. The wait doubles every time up to [`max_delay`](Self::max_delay),
/// and a random part of up to half of it is left out, so that hosts which lost the same server
/// do not all come back at once.
///
/// ```
/// use std::time::Duration;
/// use orion_core::{Agent, AgentConfig, RetryPolicy};
///
/// let mut agent = Agent::new(AgentConfig::default());
/// agent.set_retry_policy(RetryPolicy::new(3).with_delay(Duration::from_secs(1)));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RetryPolicy {
    /// How often one generation is tried in all. 0 and 1 both mean no retry.
    pub max_attempts: u32,
    /// The longest wait before the first retry. 500 ms by default.
    pub delay: Duration,
    /// The longest wait before any retry. 30 seconds by default.
    pub max_delay: Duration,
}

impl RetryPolicy {
    /// Try each generation up to `max_attempts` times, with the default delays.
    pub fn new(max_attempts: u32) -> Self {
        Self {
            max_attempts,
            delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
        }
    }

    /// Set the longest wait before the first retry.
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Set the longest wait before any retry.
    pub fn with_max_delay(mut self, max_delay: Duration) -> Self {
        self.max_delay = max_delay;
        self
    }

    /// How long to wait once `failed` attempts have failed, or `None` to give up.
    pub(crate) fn wait_after(&self, failed: u32) -> Option<Duration> {
        if failed >= self.max_attempts {
            return None;
        }
        let doubled = 2u32.saturating_pow(failed.saturating_sub(1));
        let longest = self.delay.saturating_mul(doubled).min(self.max_delay);
        // Each `RandomState` has new keys, which saves a dependency for random numbers.
        let random = RandomState::new().build_hasher().finish() as f64 / u64::MAX as f64;
        Some(longest / 2 + (longest / 2).mul_f64(random))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wait_doubles_up_to_its_limit_and_varies() {
        let policy = RetryPolicy::new(u32::MAX)
            .with_delay(Duration::from_secs(1))
            .with_max_delay(Duration::from_secs(5));
        for (failed, longest) in [(1, 1), (2, 2), (3, 4), (4, 5), (40, 5), (u32::MAX - 1, 5)] {
            let longest = Duration::from_secs(longest);
            let waits: Vec<Duration> = (0..50)
                .map(|_| policy.wait_after(failed).unwrap())
                .collect();
            assert!(waits
                .iter()
                .all(|wait| (longest / 2..=longest).contains(wait)));
            assert!(waits.iter().any(|wait| *wait != waits[0]));
        }
    }

    #[test]
    fn it_gives_up_after_the_last_attempt() {
        assert!(RetryPolicy::new(3).wait_after(2).is_some());
        for (attempts, failed) in [(3, 3), (1, 1), (0, 1)] {
            assert_eq!(RetryPolicy::new(attempts).wait_after(failed), None);
        }
    }

    #[test]
    fn a_wait_too_long_to_count_is_cut_to_the_limit() {
        let policy = RetryPolicy::new(5).with_delay(Duration::MAX);
        assert!(policy.wait_after(4).unwrap() <= policy.max_delay);
    }
}
