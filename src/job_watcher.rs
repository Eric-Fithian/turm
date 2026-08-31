use std::collections::HashSet;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::LazyLock;
use std::thread;
use std::time::{Duration, Instant};

use crossbeam::channel::Sender;
use regex::Regex;

use crate::app::{AppMessage, Job, JobSource};

// Match Slurm's documented percent escapes in stdout and stderr filename patterns.
static PATH_REGEX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"%(%|A|a|J|j|N|n|s|t|u|x)").unwrap());

const RECENT_REFRESH_INTERVAL: Duration = Duration::from_secs(30);
const ACTIVE_STATES: &[&str] = &[
    "CONFIGURING",
    "COMPLETING",
    "PENDING",
    "PREEMPTED",
    "REQUEUED",
    "REQUEUE_FED",
    "REQUEUE_HOLD",
    "RESIZING",
    "RUNNING",
    "SIGNALING",
    "SPECIAL_EXIT",
    "STAGE_OUT",
    "STOPPED",
    "SUSPENDED",
];

const SBATCH_VALUE_FLAGS: &[&str] = &[
    "-A",
    "-a",
    "-b",
    "-c",
    "-C",
    "-d",
    "-D",
    "-e",
    "-i",
    "-J",
    "-L",
    "-M",
    "-n",
    "-N",
    "-o",
    "-p",
    "-q",
    "-t",
    "-w",
    "-x",
    "--account",
    "--array",
    "--begin",
    "--bb",
    "--bbf",
    "--comment",
    "--chdir",
    "--constraint",
    "--container",
    "--cpus-per-gpu",
    "--cpus-per-task",
    "--deadline",
    "--dependency",
    "--distribution",
    "--error",
    "--exclude",
    "--export",
    "--extra",
    "--gid",
    "--gpus",
    "--gpus-per-node",
    "--gpus-per-socket",
    "--gpus-per-task",
    "--gres",
    "--input",
    "--job-name",
    "--licenses",
    "--mail-type",
    "--mail-user",
    "--mcs-label",
    "--mem",
    "--mem-per-cpu",
    "--mem-per-gpu",
    "--network",
    "--nodelist",
    "--nodes",
    "--ntasks",
    "--ntasks-per-node",
    "--output",
    "--partition",
    "--qos",
    "--reservation",
    "--signal",
    "--time",
    "--time-min",
    "--uid",
    "--wckey",
];

struct JobWatcher {
    app: Sender<AppMessage>,
    interval: Duration,
    squeue_args: Vec<String>,
    recent_limit: usize,
    recent_jobs: Vec<Job>,
    recent_refreshed: Option<Instant>,
}

struct RecentJob {
    job: Job,
    end: String,
    working_dir: String,
}

pub struct JobWatcherHandle {}

impl JobWatcher {
    const OUTPUT_SEPARATOR: &'static str = "###turm###";
    const SQUEUE_FIELDS: [&'static str; 19] = [
        "jobid",
        "name",
        "state",
        "username",
        "timeused",
        "timelimit",
        "StartTime",
        "tres-alloc",
        "partition",
        "nodelist",
        "stdout",
        "stderr",
        "command",
        "statecompact",
        "reason",
        "ArrayJobID",
        "ArrayTaskID",
        "NodeList",
        "WorkDir",
    ];
    const SACCT_FORMAT: &'static str = concat!(
        "JobID%64,JobName%256,Account%128,Partition%128,State%64,",
        "Elapsed%64,Timelimit%64,AllocTRES%1024,NodeList%1024,Start%64,End%64,",
        "StdOut%1024,StdErr%1024,WorkDir%1024,User%128"
    );
    const SACCT_FIELD_COUNT: usize = 15;

    fn new(
        app: Sender<AppMessage>,
        interval: Duration,
        squeue_args: Vec<String>,
        recent_limit: usize,
    ) -> Self {
        Self {
            app,
            interval,
            squeue_args,
            recent_limit,
            recent_jobs: Vec::new(),
            recent_refreshed: None,
        }
    }

    fn run(&mut self) {
        loop {
            let live_jobs = match self.fetch_live_jobs() {
                Ok(jobs) => jobs,
                Err(error) => {
                    self.fail(error);
                    return;
                }
            };

            if self.recent_limit > 0
                && self
                    .recent_refreshed
                    .is_none_or(|last| last.elapsed() >= RECENT_REFRESH_INTERVAL)
            {
                self.recent_jobs = match self.fetch_recent_jobs() {
                    Ok(jobs) => jobs,
                    Err(error) => {
                        self.fail(error);
                        return;
                    }
                };
                self.recent_refreshed = Some(Instant::now());
            }

            let live_ids: HashSet<String> = live_jobs.iter().map(Job::id).collect();
            let mut jobs = live_jobs;
            jobs.extend(
                self.recent_jobs
                    .iter()
                    .filter(|job| !live_ids.contains(&job.id()))
                    .take(self.recent_limit)
                    .cloned(),
            );
            if self.app.send(AppMessage::Jobs(jobs)).is_err() {
                return;
            }
            thread::sleep(self.interval);
        }
    }

    fn fail(&self, error: String) {
        self.app.send(AppMessage::Fatal(error)).unwrap();
    }

    fn fetch_live_jobs(&self) -> Result<Vec<Job>, String> {
        let output_format = Self::SQUEUE_FIELDS
            .map(|field| field.to_owned() + ":" + Self::OUTPUT_SEPARATOR)
            .join(",");
        let mut command = Command::new("squeue");
        command
            .args(&self.squeue_args)
            .arg("--array")
            .arg("--noheader")
            .arg("--Format")
            .arg(output_format);
        let output = command_stdout(&mut command, "squeue")?;
        output
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(Self::parse_squeue_line)
            .collect()
    }

    fn fetch_recent_jobs(&self) -> Result<Vec<Job>, String> {
        let user =
            env::var("USER").map_err(|_| "USER is required to query recent jobs".to_string())?;
        let mut command = Command::new("sacct");
        command
            .arg("--user")
            .arg(&user)
            .arg("--allocations")
            .arg("--parsable2")
            .arg("--noheader")
            .arg("--starttime=now-30days")
            .arg(format!("--format={}", Self::SACCT_FORMAT));
        let output = command_stdout(&mut command, "sacct recent jobs")?;
        let mut jobs: Vec<RecentJob> = output
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(|line| Self::parse_sacct_line(line, &user))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .filter(|recent| !is_active_state(&recent.job.state))
            .filter(|recent| !recent.job.job_id.contains('.'))
            .collect();
        jobs.sort_by(|left, right| right.end.cmp(&left.end));

        let mut seen = HashSet::new();
        jobs.retain(|recent| seen.insert(recent.job.id()));
        jobs.truncate(self.recent_limit);

        for recent in &mut jobs {
            if let Some(cached) = self
                .recent_jobs
                .iter()
                .find(|cached| cached.id() == recent.job.id())
            {
                recent.job.submit_script = cached.submit_script.clone();
                recent.job.command = cached.command.clone();
                continue;
            }
            let submit_line = self.fetch_submit_line(&recent.job.id())?;
            recent.job.submit_script = script_from_submit_line(&submit_line, &recent.working_dir);
            recent.job.command = submit_line;
        }
        Ok(jobs.into_iter().map(|recent| recent.job).collect())
    }

    fn fetch_submit_line(&self, job_id: &str) -> Result<String, String> {
        let mut command = Command::new("sacct");
        command
            .arg("--jobs")
            .arg(job_id)
            .arg("--allocations")
            .arg("--parsable2")
            .arg("--noheader")
            .arg("--format=SubmitLine%2048");
        let output = command_stdout(&mut command, &format!("sacct submit line for {job_id}"))?;
        let submit_line = output
            .lines()
            .find(|line| !line.trim().is_empty())
            .unwrap_or_default()
            .trim();
        Ok(submit_line
            .strip_suffix('|')
            .unwrap_or(submit_line)
            .to_string())
    }

    fn parse_squeue_line(line: &str) -> Result<Job, String> {
        let parts: Vec<_> = line.split(Self::OUTPUT_SEPARATOR).collect();
        if parts.len() != Self::SQUEUE_FIELDS.len() + 1 {
            return Err(format!(
                "squeue returned {} fields; expected {}: {line}",
                parts.len().saturating_sub(1),
                Self::SQUEUE_FIELDS.len()
            ));
        }

        let id = parts[0];
        let name = parts[1];
        let user = parts[3];
        let array_job_id = parts[15];
        let array_task_id = parts[16];
        let node_list = parts[17];
        let working_dir = parts[18];
        let command = parts[12];

        Ok(Job {
            job_id: id.to_owned(),
            array_id: array_job_id.to_owned(),
            array_step: (array_task_id != "N/A").then(|| array_task_id.to_owned()),
            name: name.to_owned(),
            state: parts[2].to_owned(),
            state_compact: parts[13].to_owned(),
            reason: usable_value(parts[14]).filter(|reason| reason != "None"),
            user: user.to_owned(),
            time: parts[4].to_owned(),
            time_limit: parts[5].to_owned(),
            start_time: parts[6].to_owned(),
            tres: parts[7].to_owned(),
            partition: parts[8].to_owned(),
            nodelist: parts[9].to_owned(),
            stdout: Self::resolve_squeue_path(
                parts[10],
                array_job_id,
                array_task_id,
                id,
                node_list,
                user,
                name,
                working_dir,
            ),
            stderr: Self::resolve_squeue_path(
                parts[11],
                array_job_id,
                array_task_id,
                id,
                node_list,
                user,
                name,
                working_dir,
            ),
            submit_script: script_from_command(command, working_dir),
            command: command.to_owned(),
            source: JobSource::Queue,
        })
    }

    fn parse_sacct_line(line: &str, query_user: &str) -> Result<RecentJob, String> {
        let parts: Vec<_> = line.split('|').collect();
        if parts.len() != Self::SACCT_FIELD_COUNT {
            return Err(format!(
                "sacct returned {} fields; expected {}: {line}",
                parts.len(),
                Self::SACCT_FIELD_COUNT
            ));
        }

        let id = parts[0];
        let name = parts[1];
        let state = base_state(parts[4]);
        let nodelist = parts[8];
        let working_dir = parts[13];
        let user = usable_value(parts[14]).unwrap_or_else(|| query_user.to_string());
        let (array_id, array_step) = job_id_parts(id);
        let array_task = array_step.clone().unwrap_or_else(|| "N/A".to_string());

        Ok(RecentJob {
            job: Job {
                job_id: id.to_owned(),
                array_id: array_id.clone(),
                array_step,
                name: name.to_owned(),
                state: state.to_owned(),
                state_compact: compact_state(state).to_owned(),
                reason: None,
                user,
                time: parts[5].to_owned(),
                time_limit: parts[6].to_owned(),
                start_time: parts[9].to_owned(),
                tres: parts[7].to_owned(),
                partition: parts[3].to_owned(),
                nodelist: nodelist.to_owned(),
                stdout: Self::resolve_path(
                    parts[11],
                    &array_id,
                    &array_task,
                    id,
                    nodelist,
                    query_user,
                    name,
                    working_dir,
                ),
                stderr: Self::resolve_path(
                    parts[12],
                    &array_id,
                    &array_task,
                    id,
                    nodelist,
                    query_user,
                    name,
                    working_dir,
                ),
                submit_script: None,
                command: String::new(),
                source: JobSource::Recent,
            },
            end: parts[10].to_owned(),
            working_dir: working_dir.to_owned(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_squeue_path(
        path: &str,
        array_master: &str,
        array_id: &str,
        id: &str,
        host: &str,
        user: &str,
        name: &str,
        working_dir: &str,
    ) -> Option<PathBuf> {
        let path = if path.trim().is_empty() {
            if array_id == "N/A" {
                "slurm-%J.out".to_string()
            } else {
                "slurm-%A_%a.out".to_string()
            }
        } else {
            path.to_string()
        };
        Self::resolve_path(
            &path,
            array_master,
            array_id,
            id,
            host,
            user,
            name,
            working_dir,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_path(
        path: &str,
        array_master: &str,
        array_id: &str,
        id: &str,
        host: &str,
        user: &str,
        name: &str,
        working_dir: &str,
    ) -> Option<PathBuf> {
        let mut path = usable_value(path)?;
        let slurm_no_value = "4294967294";
        let array_id = if array_id == "N/A" {
            slurm_no_value
        } else {
            array_id
        };

        for capture in PATH_REGEX
            .captures_iter(&path.clone())
            .collect::<Vec<_>>()
            .iter()
            .rev()
        {
            let matched = capture.get(0).unwrap();
            let replacement = match matched.as_str() {
                "%%" => "%",
                "%A" => array_master,
                "%a" => array_id,
                "%J" | "%j" => id,
                "%N" => host.split(',').next().unwrap_or(host),
                "%n" | "%t" => "0",
                "%s" => "batch",
                "%u" => user,
                "%x" => name,
                _ => unreachable!(),
            };
            path.replace_range(matched.range(), replacement);
        }

        let path = PathBuf::from(path);
        Some(if path.is_absolute() {
            path
        } else {
            PathBuf::from(working_dir).join(path)
        })
    }
}

impl JobWatcherHandle {
    pub fn new(
        app: Sender<AppMessage>,
        interval: Duration,
        squeue_args: Vec<String>,
        recent_limit: usize,
    ) -> Self {
        let mut actor = JobWatcher::new(app, interval, squeue_args, recent_limit);
        thread::spawn(move || actor.run());
        Self {}
    }
}

fn command_stdout(command: &mut Command, label: &str) -> Result<String, String> {
    let output = command
        .output()
        .map_err(|error| format!("failed to execute {label}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{label} exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|error| format!("{label} returned invalid UTF-8: {error}"))
}

fn usable_value(value: &str) -> Option<String> {
    let value = value.trim();
    (!matches!(value, "" | "-" | "(null)" | "/dev/null" | "N/A")).then(|| value.to_string())
}

fn base_state(state: &str) -> &str {
    state
        .split(|character: char| character.is_whitespace() || character == '+')
        .next()
        .unwrap_or(state)
}

fn is_active_state(state: &str) -> bool {
    ACTIVE_STATES.contains(&base_state(state))
}

fn compact_state(state: &str) -> &str {
    match state {
        "BOOT_FAIL" => "BF",
        "CANCELLED" => "CA",
        "COMPLETED" => "CD",
        "DEADLINE" => "DL",
        "FAILED" => "F",
        "NODE_FAIL" => "NF",
        "OUT_OF_MEMORY" => "OOM",
        "PREEMPTED" => "PR",
        "REVOKED" => "RV",
        "TIMEOUT" => "TO",
        _ => state,
    }
}

fn job_id_parts(job_id: &str) -> (String, Option<String>) {
    if let Some((master, task)) = job_id.rsplit_once('_') {
        if master.chars().all(|character| character.is_ascii_digit())
            && task.chars().all(|character| character.is_ascii_digit())
        {
            return (master.to_string(), Some(task.to_string()));
        }
    }
    (job_id.to_string(), None)
}

fn script_from_command(command: &str, working_dir: &str) -> Option<PathBuf> {
    let command = usable_value(command)?;
    let path = PathBuf::from(command);
    Some(if path.is_absolute() {
        path
    } else {
        PathBuf::from(working_dir).join(path)
    })
}

fn script_from_submit_line(submit_line: &str, working_dir: &str) -> Option<PathBuf> {
    let tokens: Vec<_> = submit_line.split_whitespace().collect();
    let mut index = match tokens
        .first()
        .and_then(|token| Path::new(token).file_name())
    {
        Some(command) if command == "sbatch" || command == "srun" => 1,
        _ => 0,
    };

    while index < tokens.len() {
        let token = tokens[index];
        if token == "--wrap" || token.starts_with("--wrap=") {
            return None;
        }
        if token.starts_with("--") && token.contains('=') {
            index += 1;
            continue;
        }
        if token.starts_with('-') {
            index += if SBATCH_VALUE_FLAGS.contains(&token)
                && index + 1 < tokens.len()
                && !tokens[index + 1].starts_with('-')
            {
                2
            } else {
                1
            };
            continue;
        }
        return script_from_command(token, working_dir);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_squeue_line(fields: &[&str]) -> String {
        assert_eq!(fields.len(), JobWatcher::SQUEUE_FIELDS.len());
        fields
            .iter()
            .map(|field| format!("{field}{}", JobWatcher::OUTPUT_SEPARATOR))
            .collect()
    }

    fn live_fields() -> [&'static str; 19] {
        [
            "12345",
            "my-job",
            "RUNNING",
            "alice",
            "1:00:00",
            "4:00:00",
            "2024-01-01T00:00:00",
            "cpu=4",
            "gpu",
            "node01",
            "/scratch/%j.out",
            "(null)",
            "/home/alice/job.sh",
            "R",
            "None",
            "12345",
            "N/A",
            "node01",
            "/home/alice",
        ]
    }

    #[test]
    fn parses_live_job_and_exact_paths() {
        let job = JobWatcher::parse_squeue_line(&make_squeue_line(&live_fields())).unwrap();
        assert_eq!(job.id(), "12345");
        assert_eq!(job.stdout, Some(PathBuf::from("/scratch/12345.out")));
        assert_eq!(job.stderr, None);
        assert_eq!(job.submit_script, Some(PathBuf::from("/home/alice/job.sh")));
        assert!(job.source == JobSource::Queue);
    }

    #[test]
    fn malformed_squeue_line_is_an_error() {
        let error = JobWatcher::parse_squeue_line("1###turm###2###turm###")
            .err()
            .unwrap();
        assert!(error.contains("expected 19"));
    }

    #[test]
    fn resolves_array_filename_patterns() {
        let path = JobWatcher::resolve_path(
            "/logs/%A_%a-%u-%x.out",
            "200",
            "7",
            "201",
            "node01",
            "alice",
            "simulation",
            "/work",
        );
        assert_eq!(
            path,
            Some(PathBuf::from("/logs/200_7-alice-simulation.out"))
        );
    }

    #[test]
    fn rejects_non_file_paths() {
        for value in ["", "-", "(null)", "/dev/null", "N/A"] {
            assert_eq!(
                JobWatcher::resolve_path(value, "1", "N/A", "1", "", "alice", "job", "/work"),
                None
            );
        }
    }

    #[test]
    fn parses_recent_job() {
        let line = concat!(
            "123_4|done|acct|gpu|COMPLETED|00:10:00|01:00:00|cpu=4,gres/gpu=1|node01|",
            "2026-08-31T10:00:00|2026-08-31T10:10:00|logs/%A_%a.out|(null)|/work|alice"
        );
        let recent = JobWatcher::parse_sacct_line(line, "alice").unwrap();
        assert_eq!(recent.job.id(), "123_4");
        assert_eq!(recent.job.state_compact, "CD");
        assert_eq!(
            recent.job.stdout,
            Some(PathBuf::from("/work/logs/123_4.out"))
        );
        assert_eq!(recent.job.stderr, None);
        assert!(recent.job.source == JobSource::Recent);
    }

    #[test]
    fn finds_submit_script_after_sbatch_options() {
        assert_eq!(
            script_from_submit_line("sbatch -A acct --time 01:00:00 jobs/train.sbatch", "/work"),
            Some(PathBuf::from("/work/jobs/train.sbatch"))
        );
        assert_eq!(
            script_from_submit_line("sbatch --wrap='hostname'", "/work"),
            None
        );
    }

    #[test]
    fn classifies_active_and_terminal_states() {
        assert!(is_active_state("RUNNING"));
        assert!(is_active_state("PENDING+"));
        assert!(!is_active_state("COMPLETED"));
        assert!(!is_active_state("CANCELLED by 1000"));
    }
}
