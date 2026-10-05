//go:build !windows

package kubo

import "os"

// bindToParent is needed on Windows only: elsewhere filenest is stopped with
// a signal it handles by stopping the daemon, and service managers such as
// systemd stop the daemon with it.
func bindToParent(*os.Process) (release func(), err error) { return func() {}, nil }
