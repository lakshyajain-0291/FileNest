package kubo

import (
	"bytes"
	"encoding/hex"
	"testing"

	"golang.org/x/sys/windows"
)

// The daemon must not get a console window: closing it would kill IPFS
// (hideConsole).
func TestDaemonHasNoConsoleWindow(t *testing.T) {
	binary := testBinary(t)
	p := startNode(t, binary, hex.EncodeToString(bytes.Repeat([]byte{7}, 32)), nil)
	attr := running(p).cmd.SysProcAttr
	if attr == nil || attr.CreationFlags&windows.CREATE_NO_WINDOW == 0 || !attr.HideWindow {
		t.Errorf("daemon started with %+v, want CREATE_NO_WINDOW and HideWindow", attr)
	}
}
