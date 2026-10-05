#!/usr/bin/env bash
# peerctl.sh -- starts, stops and inspects the filenestd peers of the FileNest
# experiment harness on this machine; fnharness.processes runs it over SSH.
#
# Usage: peerctl.sh WORKDIR COMMAND [ARGS...]
#
# Peer NAME lives in WORKDIR/NAME:
#   identity.key  libp2p identity, created by filenestd and kept across runs
#   peer.log      stdout and stderr of every incarnation, appended
#   trace.jsonl   filenestd -trace output, when enabled
#   pid           process ID of the current incarnation
#   log.offset    size of peer.log when the current incarnation started
#
# Commands print one machine-readable line per peer, "<word> NAME [VALUE]":
#   start NAME -- BINARY ARGS...  start BINARY in a session of its own, detached
#                                 from this shell: "started NAME PID"
#   batch-start                   start several peers; stdin has one line per
#                                 peer: NAME, BINARY and ARGS separated by tabs
#   wait-ready TIMEOUT NAME...    wait until each peer's current incarnation has
#                                 printed its API address, then print
#                                 "p2p NAME ADDR" per p2p address, "api NAME
#                                 ADDR" and "ready NAME"; for a peer that exits
#                                 or is not ready within TIMEOUT seconds print
#                                 "failed NAME REASON" and its last log lines as
#                                 "log NAME LINE", and exit with status 1
#   kill NAME...                  SIGKILL: "killed NAME", or "dead NAME" if it
#                                 was not running
#   term TIMEOUT NAME...          SIGTERM, then SIGKILL for peers still running
#                                 after TIMEOUT seconds: "stopped NAME",
#                                 "killed NAME" or "dead NAME"
#   alive NAME...                 "alive NAME" or "dead NAME"
#   clean NAME...                 empty a stopped peer's directory except
#                                 identity.key: "cleaned NAME"
#   collect NAME...               gzipped tar (paths NAME/peer.log and
#                                 NAME/trace.jsonl, where present) on stdout
#
# A process is signalled only while it is the one recorded in the peer's pid
# file and its command line still names the peer's identity file: PIDs are
# reused, and this script must never signal a process it did not start.
set -euo pipefail

usage() {
	echo "usage: peerctl.sh WORKDIR COMMAND [ARGS...] (commands: see the header of $0)" >&2
	exit 2
}

check_name() {
	if [[ ! $1 =~ ^[A-Za-z0-9_-]+$ ]]; then
		echo "peerctl: invalid peer name '$1'" >&2
		exit 2
	fi
}

check_seconds() {
	if [[ ! $1 =~ ^[0-9]+$ ]]; then
		echo "peerctl: invalid timeout '$1'" >&2
		exit 2
	fi
}

# owns PID DIR: whether process PID runs with DIR/identity.key among its
# arguments. A zombie has an empty command line, so it counts as gone.
owns() {
	local arg args
	[[ $1 =~ ^[0-9]+$ && -r /proc/$1/cmdline ]] || return 1
	mapfile -d '' -t args 2>/dev/null <"/proc/$1/cmdline" || return 1
	for arg in "${args[@]}"; do
		[[ $arg == "$2/identity.key" ]] && return 0
	done
	return 1
}

# pid_of NAME prints the PID of NAME's running process, or nothing.
pid_of() {
	local dir=$workdir/$1 pid
	[[ -f $dir/pid ]] || return 0
	pid=$(<"$dir/pid")
	if owns "$pid" "$dir"; then
		echo "$pid"
	fi
}

# await_exit PID DIR SECONDS waits until PID no longer runs the peer in DIR.
await_exit() {
	local end=$((SECONDS + $3))
	while owns "$1" "$2"; do
		if ((SECONDS >= end)); then
			echo "peerctl: process $1 did not exit" >&2
			return 1
		fi
		sleep 0.05
	done
}

# start_one NAME BINARY ARGS... starts a peer. setsid gives it a session of its
# own, so it outlives the SSH connection; it is not a process group leader
# here (no job control), so setsid execs in place and $! is the peer's PID.
start_one() {
	local name=$1 dir log offset=0 pid
	shift
	check_name "$name"
	dir=$workdir/$name
	log=$dir/peer.log
	mkdir -p "$dir"
	if [[ -n $(pid_of "$name") ]]; then
		echo "peerctl: $name is already running" >&2
		return 1
	fi
	if [[ -f $log ]]; then
		offset=$(stat -c %s "$log")
	fi
	echo "$offset" >"$dir/log.offset"
	(cd "$dir" && exec setsid nohup "$@" >>"$log" 2>&1 </dev/null) &
	pid=$!
	echo "$pid" >"$dir/pid"
	echo "started $name $pid"
}

batch_start() {
	local fields
	while IFS=$'\t' read -r -a fields; do
		if ((${#fields[@]})); then
			start_one "${fields[@]}"
		fi
	done
}

# incarnation_log NAME prints what NAME's current incarnation has logged.
incarnation_log() {
	local dir=$workdir/$1 offset=0
	if [[ -f $dir/log.offset ]]; then
		offset=$(<"$dir/log.offset")
	fi
	tail -c "+$((offset + 1))" "$dir/peer.log" 2>/dev/null || true
}

report_ready() {
	local name=$1 line
	while IFS= read -r line; do
		case $line in
		"p2p address: "*) echo "p2p $name ${line#p2p address: }" ;;
		"api address: "*) echo "api $name ${line#api address: }" ;;
		esac
	done <<<"$2"
	echo "ready $name"
}

report_failure() {
	local name=$1 line
	echo "failed $name $2"
	while IFS= read -r line; do
		echo "log $name $line"
	done < <(tail -n 20 <<<"$3")
}

wait_ready() {
	local timeout=$1 status=0 name text
	shift
	check_seconds "$timeout"
	local end=$((SECONDS + timeout)) next
	local pending=("$@")
	while ((${#pending[@]})); do
		next=()
		for name in "${pending[@]}"; do
			check_name "$name"
			text=$(incarnation_log "$name")
			if [[ $'\n'$text == *$'\n'"api address: "* ]]; then
				report_ready "$name" "$text"
			elif [[ -z $(pid_of "$name") ]]; then
				report_failure "$name" exited "$text"
				status=1
			elif ((SECONDS >= end)); then
				report_failure "$name" timeout "$text"
				status=1
			else
				next+=("$name")
			fi
		done
		pending=("${next[@]}")
		if ((${#pending[@]})); then
			sleep 0.1
		fi
	done
	return "$status"
}

kill_peers() {
	local name pid
	for name; do
		check_name "$name"
		pid=$(pid_of "$name")
		if [[ -z $pid ]]; then
			echo "dead $name"
			continue
		fi
		kill -KILL "$pid" 2>/dev/null || true
		await_exit "$pid" "$workdir/$name" 5
		rm -f "$workdir/$name/pid"
		echo "killed $name"
	done
}

term_peers() {
	local timeout=$1 name pid
	shift
	check_seconds "$timeout"
	local -A pids=()
	for name; do
		check_name "$name"
		pid=$(pid_of "$name")
		if [[ -z $pid ]]; then
			echo "dead $name"
			continue
		fi
		kill -TERM "$pid" 2>/dev/null || true
		pids[$name]=$pid
	done
	local end=$((SECONDS + timeout))
	while ((${#pids[@]})); do
		for name in "${!pids[@]}"; do
			if ! owns "${pids[$name]}" "$workdir/$name"; then
				rm -f "$workdir/$name/pid"
				echo "stopped $name"
				unset "pids[$name]"
			fi
		done
		if ((${#pids[@]} == 0 || SECONDS >= end)); then
			break
		fi
		sleep 0.1
	done
	for name in "${!pids[@]}"; do
		kill -KILL "${pids[$name]}" 2>/dev/null || true
		await_exit "${pids[$name]}" "$workdir/$name" 5
		rm -f "$workdir/$name/pid"
		echo "killed $name"
	done
}

alive_peers() {
	local name
	for name; do
		check_name "$name"
		if [[ -n $(pid_of "$name") ]]; then
			echo "alive $name"
		else
			echo "dead $name"
		fi
	done
}

clean_peers() {
	local name dir
	for name; do
		check_name "$name"
		dir=$workdir/$name
		if [[ -n $(pid_of "$name") ]]; then
			echo "peerctl: $name is running; not cleaning it" >&2
			return 1
		fi
		if [[ -d $dir ]]; then
			find "$dir" -mindepth 1 -maxdepth 1 ! -name identity.key -exec rm -rf -- {} +
		fi
		echo "cleaned $name"
	done
}

collect() {
	local name file files=()
	for name; do
		check_name "$name"
		for file in peer.log trace.jsonl; do
			if [[ -f $workdir/$name/$file ]]; then
				files+=("$name/$file")
			fi
		done
	done
	# -T /dev/null allows an empty archive. Status 1 only means that a file
	# changed while it was read (a live peer); the archive is still valid.
	tar -C "$workdir" -czf - -T /dev/null "${files[@]}" || (($? == 1))
}

(($# >= 2)) || usage
workdir=$1
command=$2
shift 2

case $command in
start)
	(($# >= 3)) && [[ $2 == -- ]] || usage
	name=$1
	shift 2
	start_one "$name" "$@"
	;;
batch-start) batch_start ;;
wait-ready)
	(($# >= 1)) || usage
	wait_ready "$@"
	;;
kill) kill_peers "$@" ;;
term)
	(($# >= 1)) || usage
	term_peers "$@"
	;;
alive) alive_peers "$@" ;;
clean) clean_peers "$@" ;;
collect) collect "$@" ;;
*) usage ;;
esac
