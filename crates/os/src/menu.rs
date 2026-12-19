//! The list screens' rows (a game's options, Settings and their pages, the questions asked before
//! something is done) and how a list is moved through: Up and Down choose a row (rows that only
//! say something are passed over), Left and Right change a row of choices, Cross does what the row
//! says. A list longer than the screen scrolls with the chosen row (`App::draw_list`).

/// What a row is.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// Cross does it.
    Action,
    /// One of these; Left and Right (or Cross) move through them.
    Choice(Vec<String>, usize),
    /// On or off; Cross switches it.
    Toggle(bool),
    /// Only says something (not chosen).
    Info,
    /// A heading between groups of rows (not chosen).
    Heading,
    /// Something under way: how far (0..1), said in `value`.
    Progress(f32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// What the row does (`App::activate` and `App::choose` match on it).
    pub id: &'static str,
    pub label: String,
    /// Shown at the row's right (a setting's value, a size), or under a progress bar.
    pub value: String,
    pub kind: Kind,
    /// A row that cannot be chosen now is shown dimmed and passed over.
    pub enabled: bool,
    /// Which one, for rows made from a list (a backup).
    pub arg: usize,
}

impl Row {
    pub fn action(id: &'static str, label: impl Into<String>) -> Row {
        Row { id, label: label.into(), value: String::new(), kind: Kind::Action, enabled: true, arg: 0 }
    }

    pub fn choice(id: &'static str, label: impl Into<String>, options: Vec<String>, at: usize) -> Row {
        let at = at.min(options.len().saturating_sub(1));
        Row { id, label: label.into(), value: String::new(), kind: Kind::Choice(options, at), enabled: true, arg: 0 }
    }

    pub fn toggle(id: &'static str, label: impl Into<String>, on: bool) -> Row {
        Row { id, label: label.into(), value: String::new(), kind: Kind::Toggle(on), enabled: true, arg: 0 }
    }

    pub fn info(label: impl Into<String>, value: impl Into<String>) -> Row {
        Row { id: "", label: label.into(), value: value.into(), kind: Kind::Info, enabled: true, arg: 0 }
    }

    pub fn heading(label: impl Into<String>) -> Row {
        Row { id: "", label: label.into(), value: String::new(), kind: Kind::Heading, enabled: true, arg: 0 }
    }

    pub fn progress(label: impl Into<String>, frac: f32, value: impl Into<String>) -> Row {
        Row { id: "", label: label.into(), value: value.into(), kind: Kind::Progress(frac.clamp(0.0, 1.0)), enabled: true, arg: 0 }
    }

    pub fn value(mut self, v: impl Into<String>) -> Row {
        self.value = v.into();
        self
    }

    pub fn enabled(mut self, on: bool) -> Row {
        self.enabled = on;
        self
    }

    pub fn arg(mut self, i: usize) -> Row {
        self.arg = i;
        self
    }

    /// Whether the row can be chosen.
    pub fn selectable(&self) -> bool {
        self.enabled && matches!(self.kind, Kind::Action | Kind::Choice(..) | Kind::Toggle(_))
    }
}

/// A list screen: its title, a note under it, its rows.
#[derive(Clone, Debug, Default)]
pub struct Page {
    pub title: String,
    pub note: Option<String>,
    pub rows: Vec<Row>,
}

/// The row chosen after a move of `step` (+1 down, -1 up) from `at`, wrapping and passing over
/// the rows that cannot be chosen; `at` itself when none can.
pub fn step(rows: &[Row], at: usize, step: i32) -> usize {
    let n = rows.len();
    if n == 0 {
        return 0;
    }
    let mut i = at.min(n - 1);
    for _ in 0..n {
        i = ((i as i64 + step as i64).rem_euclid(n as i64)) as usize;
        if rows[i].selectable() {
            return i;
        }
    }
    at.min(n - 1)
}

/// `at` when that row can be chosen, else the first one that can (a page's rows changed).
pub fn settle(rows: &[Row], at: usize) -> usize {
    if rows.get(at).is_some_and(Row::selectable) {
        return at;
    }
    rows.iter().position(Row::selectable).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Row> {
        vec![Row::info("about", ""), Row::action("a", "A"), Row::action("b", "B").enabled(false), Row::heading("H"), Row::toggle("c", "C", true)]
    }

    #[test]
    fn moves_pass_over_rows_that_only_say_something() {
        let r = rows();
        assert_eq!(step(&r, 1, 1), 4);
        assert_eq!(step(&r, 4, 1), 1);
        assert_eq!(step(&r, 1, -1), 4);
        assert_eq!(settle(&r, 0), 1);
        assert_eq!(settle(&r, 4), 4);
    }

    #[test]
    fn nothing_to_choose_stays_put() {
        let r = vec![Row::info("x", ""), Row::heading("y")];
        assert_eq!(step(&r, 0, 1), 0);
        assert_eq!(settle(&r, 1), 0);
    }
}
