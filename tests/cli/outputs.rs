//! Output preflight must finish before either matrix can be truncated.
use super::{cmd, setup};
use predicates::prelude::*;
use std::fs;

#[test]
fn derived_pvalues_cannot_replace_an_input_or_truncate_previous_correlations() {
    let (dir, input) = setup();
    let dir = dir.path();
    let source = dir.join("run_pvalues.tsv");
    fs::rename(input, &source).unwrap();
    let original = fs::read(&source).unwrap();
    fs::write(dir.join("run.tsv"), "previous").unwrap();

    cmd(dir)
        .arg(&source)
        .args(["pearson", "--with-pvalues", "--format", "tsv", "-o", "run.tsv"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("same file").and(predicate::str::contains("Computing").not()));
    assert_eq!(fs::read(source).unwrap(), original);
    assert_eq!(fs::read(dir.join("run.tsv")).unwrap(), b"previous");
}

#[test]
fn hard_links_to_auxiliary_inputs_and_other_outputs_are_also_conflicts() {
    let (dir, input) = setup();
    let dir = dir.path();
    fs::write(dir.join("rows"), "alpha\nbeta\n").unwrap();
    fs::write(dir.join("cov.tsv"), "id\ts1\ts2\ts3\ts4\ts5\nage\t1\t1\t2\t2\t3\n").unwrap();
    fs::write(dir.join("out.tsv"), "previous").unwrap();
    for source in ["expr.tsv", "rows", "cov.tsv", "out.tsv"] {
        let before = fs::read(dir.join(source)).unwrap();
        let pvalues = dir.join("out_pvalues.tsv");
        fs::hard_link(dir.join(source), &pvalues).unwrap();
        cmd(dir)
            .arg(&input)
            .args(["pearson", "--subset-a-file", "rows", "--covariates", "cov.tsv"])
            .args(["--format", "tsv", "--with-pvalues", "-o", "out.tsv"])
            .assert()
            .failure()
            .stderr(predicate::str::contains("same file"));
        assert_eq!(fs::read(dir.join(source)).unwrap(), before);
        assert_eq!(fs::read(dir.join("out.tsv")).unwrap(), b"previous");
        fs::remove_file(pvalues).unwrap();
    }
}

#[test]
fn existing_results_can_still_be_replaced() {
    let (dir, input) = setup();
    let result = dir.path().join("out.tsv");
    fs::write(&result, "previous").unwrap();
    cmd(dir.path()).arg(input).args(["pearson", "--format", "tsv", "-o", "out.tsv"]).assert().success();
    assert!(fs::read_to_string(result).unwrap().contains("zeta"));
}

#[test]
fn legacy_archive_conflict_leaves_no_partial_files() {
    let (dir, input) = setup();
    let dir = dir.path();
    let archive = dir.join("expr_pearson_correlations.tar.gz");
    let original = fs::read(&input).unwrap();
    fs::hard_link(&input, &archive).unwrap();
    cmd(dir)
        .arg(&input)
        .args(["pearson", "--legacy-tar"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("same file"));
    assert_eq!(fs::read(input).unwrap(), original);
    assert_eq!(fs::read_dir(dir).unwrap().count(), 2);
}

#[cfg(unix)]
#[test]
fn a_dangling_link_must_not_join_two_new_outputs() {
    let (dir, input) = setup();
    let dir = dir.path();
    std::os::unix::fs::symlink("out_pvalues.tsv", dir.join("out.tsv")).unwrap();
    cmd(dir)
        .arg(input)
        .args(["pearson", "--with-pvalues", "--format", "tsv", "-o", "out.tsv"])
        .assert()
        .failure();
    assert!(!dir.join("out_pvalues.tsv").exists());
}

#[test]
fn legacy_archive_leaves_unrelated_partial_files_alone() {
    let (dir, input) = setup();
    let dir = dir.path();
    let old_corr = dir.join(".expr_pearson_correlations.tsv.partial");
    let old_p = dir.join(".expr_pearson_pvalues.tsv.partial");
    let previous = dir.join("previous.tsv");
    fs::write(&old_corr, "another run").unwrap();
    fs::write(&previous, "previous results").unwrap();
    fs::hard_link(&previous, &old_p).unwrap();

    cmd(dir).arg(input).args(["pearson", "--legacy-tar", "--with-pvalues"]).assert().success();
    assert_eq!(fs::read(previous).unwrap(), b"previous results");
    assert_eq!(fs::read(old_corr).unwrap(), b"another run");
    assert_eq!(fs::read(old_p).unwrap(), b"previous results");
    assert!(dir.join("expr_pearson_correlations.tar.gz").is_file());
    assert_eq!(fs::read_dir(dir).unwrap().count(), 5);
}
