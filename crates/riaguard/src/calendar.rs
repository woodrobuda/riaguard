// Copyright 2026 Roy Woods
// SPDX-License-Identifier: Apache-2.0

//! Weekday calendar and an approximate NYSE holiday set.
//! Ad-hoc closures are not included, matching `quality.NYSEApproxCalendar`.

use std::collections::BTreeSet;

use chrono::{Datelike, Duration, NaiveDate, Weekday};

pub fn is_weekend(d: NaiveDate) -> bool {
    matches!(d.weekday(), Weekday::Sat | Weekday::Sun)
}

pub fn bdate_range(start: NaiveDate, periods: usize) -> Vec<NaiveDate> {
    let mut d = start;
    let mut out = Vec::with_capacity(periods);
    while out.len() < periods {
        if !is_weekend(d) {
            out.push(d);
        }
        d += Duration::days(1);
    }
    out
}

pub fn bdate_between(start: NaiveDate, end: NaiveDate) -> Vec<NaiveDate> {
    if end < start {
        return vec![];
    }
    let mut d = start;
    let mut out = Vec::new();
    while d <= end {
        if !is_weekend(d) {
            out.push(d);
        }
        d += Duration::days(1);
    }
    out
}

fn nearest_workday(d: NaiveDate) -> NaiveDate {
    match d.weekday() {
        Weekday::Sat => d - Duration::days(1),
        Weekday::Sun => d + Duration::days(1),
        _ => d,
    }
}

fn nth_weekday(year: i32, month: u32, dow: Weekday, n: i32) -> NaiveDate {
    if n > 0 {
        let mut d = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
        while d.weekday() != dow {
            d += Duration::days(1);
        }
        d + Duration::days((n as i64 - 1) * 7)
    } else {
        let first_next = if month == 12 {
            NaiveDate::from_ymd_opt(year + 1, 1, 1).unwrap()
        } else {
            NaiveDate::from_ymd_opt(year, month + 1, 1).unwrap()
        };
        let mut d = first_next - Duration::days(1);
        while d.weekday() != dow {
            d -= Duration::days(1);
        }
        d
    }
}

fn easter_sunday(year: i32) -> NaiveDate {
    let a = year % 19;
    let b = year / 100;
    let c = year % 100;
    let d = b / 4;
    let e = b % 4;
    let f = (b + 8) / 25;
    let g = (b - f + 1) / 3;
    let h = (19 * a + b - d - g + 15) % 30;
    let i = c / 4;
    let k = c % 4;
    let l = (32 + 2 * e + 2 * i - h - k) % 7;
    let m = (a + 11 * h + 22 * l) / 451;
    let month = (h + l - 7 * m + 114) / 31;
    let day = (h + l - 7 * m + 114) % 31 + 1;
    NaiveDate::from_ymd_opt(year, month as u32, day as u32).expect("easter")
}

/// Holiday dates in `[start, end]`, before the NYSE New-Year's-Friday exception.
pub fn nyse_holidays(start: NaiveDate, end: NaiveDate) -> BTreeSet<NaiveDate> {
    let mut hol = BTreeSet::new();
    let y0 = start.year() - 1;
    let y1 = end.year() + 1;
    for year in y0..=y1 {
        let mut dates = vec![
            nearest_workday(NaiveDate::from_ymd_opt(year, 1, 1).unwrap()),
            nth_weekday(year, 1, Weekday::Mon, 3),
            nth_weekday(year, 2, Weekday::Mon, 3),
            easter_sunday(year) - Duration::days(2),
            nth_weekday(year, 5, Weekday::Mon, -1),
            nearest_workday(NaiveDate::from_ymd_opt(year, 7, 4).unwrap()),
            nth_weekday(year, 9, Weekday::Mon, 1),
            nth_weekday(year, 11, Weekday::Thu, 4),
            nearest_workday(NaiveDate::from_ymd_opt(year, 12, 25).unwrap()),
        ];
        if year >= 2022 {
            dates.push(nearest_workday(
                NaiveDate::from_ymd_opt(year, 6, 19).unwrap(),
            ));
        }
        for d in dates {
            if d >= start && d <= end {
                hol.insert(d);
            }
        }
    }
    hol
}

/// Weekdays in range, minus NYSE holidays, except 31 December is kept even if it
/// is the observed New Year's holiday (NYSE does not close the preceding Friday).
pub fn expected_sessions(start: NaiveDate, end: NaiveDate) -> Vec<NaiveDate> {
    let hol = nyse_holidays(start, end);
    bdate_between(start, end)
        .into_iter()
        .filter(|d| !hol.contains(d) || (d.month() == 12 && d.day() == 31))
        .collect()
}

pub fn parse_naive_date(s: &str) -> crate::Result<NaiveDate> {
    let date = s.chars().take(10).collect::<String>();
    NaiveDate::parse_from_str(&date, "%Y-%m-%d")
        .map_err(|e| crate::msg(format!("bad date {s}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_2024_count_and_known_closures() {
        let s = expected_sessions(
            NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            NaiveDate::from_ymd_opt(2024, 12, 31).unwrap(),
        );
        assert_eq!(s.len(), 252);
        for d in [
            "2024-01-01",
            "2024-03-29",
            "2024-06-19",
            "2024-07-04",
            "2024-12-25",
        ] {
            let day = parse_naive_date(d).unwrap();
            assert!(!s.contains(&day), "{d}");
        }
        assert!(s.contains(&NaiveDate::from_ymd_opt(2024, 10, 14).unwrap()));
        assert!(s.contains(&NaiveDate::from_ymd_opt(2024, 11, 11).unwrap()));
    }

    #[test]
    fn new_year_observed_on_prior_friday_is_kept() {
        let s = expected_sessions(
            NaiveDate::from_ymd_opt(2010, 12, 15).unwrap(),
            NaiveDate::from_ymd_opt(2011, 1, 10).unwrap(),
        );
        assert!(s.contains(&NaiveDate::from_ymd_opt(2010, 12, 31).unwrap()));
    }
}
