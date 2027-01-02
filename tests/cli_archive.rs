//! Archived inputs must contain one complete matrix, including a valid gzip trailer.
#![cfg(feature = "cli")]
#![allow(clippy::unwrap_used)]

use assert_cmd::Command;
use flate2::{Compression, write::GzEncoder};
use predicates::prelude::*;
use std::{fs, io::Write};

const TABLE: &[u8] = b"id\ts1\ts2\ts3\na\t1\t2\t3\nb\t4\t3\t2\n";

fn archive(names: &[&str]) -> Vec<u8> {
    let mut tar = tar::Builder::new(Vec::new());
    for name in names {
        let mut header = tar::Header::new_gnu();
        header.set_size(TABLE.len() as u64);
        header.set_cksum();
        tar.append_data(&mut header, name, TABLE).unwrap();
    }
    tar.into_inner().unwrap()
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(bytes).unwrap();
    gz.finish().unwrap()
}

#[test]
fn a_single_table_can_span_gzip_members() {
    let dir = tempfile::tempdir().unwrap();
    let tar = archive(&["folder/table.tsv"]);
    let (a, b) = tar.split_at(512 + TABLE.len() / 2);
    fs::write(dir.path().join("input.tgz"), [gzip(a), gzip(b)].concat()).unwrap();
    Command::cargo_bin("mincorr")
        .unwrap()
        .current_dir(dir.path())
        .args(["input.tgz", "pearson", "--format", "tsv", "-o", "-"])
        .assert()
        .success()
        .stdout(predicate::str::contains("a\t1.0\t-1.0"));
}

#[test]
fn macos_attribute_entries_are_not_tables() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("input.tgz"), gzip(&archive(&["./._table.tsv", "./table.tsv"]))).unwrap();
    Command::cargo_bin("mincorr")
        .unwrap()
        .current_dir(dir.path())
        .args(["input.tgz", "pearson", "--format", "tsv", "-o", "-"])
        .assert()
        .success()
        .stdout(predicate::str::contains("a\t1.0\t-1.0"));
}

#[test]
fn an_incomplete_or_ambiguous_archive_leaves_previous_results_alone() {
    let dir = tempfile::tempdir().unwrap();
    let tar = archive(&["table.tsv"]);
    let good = gzip(&tar);
    let mut bad_crc = good.clone();
    bad_crc[good.len() - 8] ^= 1;
    let output = dir.path().join("out.tsv");
    fs::write(&output, "previous").unwrap();
    for invalid in [
        bad_crc,
        good[..good.len() - 8].to_vec(),
        gzip(&archive(&["first.tsv", "second.tsv"])),
        [good.clone(), good].concat(),
    ] {
        fs::write(dir.path().join("input.tar.gz"), invalid).unwrap();
        Command::cargo_bin("mincorr")
            .unwrap()
            .current_dir(dir.path())
            .args(["input.tar.gz", "pearson", "--format", "tsv", "-o", "out.tsv"])
            .assert()
            .failure()
            .stderr(
                predicate::str::contains("input.tar.gz").and(predicate::str::contains("Computing").not()),
            );
        assert_eq!(fs::read(&output).unwrap(), b"previous");
    }
}
