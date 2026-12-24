//! Threads to share the work of one image between (polars-cv vendoring).

/// Threads that work on an image together.
pub trait Team {
    /// How many there are, the calling one included.
    fn size(&self) -> usize;

    /// Call `work` with each number under `pieces`, on whichever thread is
    /// free, and come back when all calls have.
    fn run(&self, pieces: usize, work: &(dyn Fn(usize) + Sync));
}
