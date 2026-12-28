// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"internal/buildcfg"
	"os"
	"strings"

	"cmd/go/internal/base"
	"cmd/go/internal/cfg"
	"cmd/go/internal/logos/settings"
)

const (
	logosReflectOptGcflag = "-d=logosreflectopt=1"
	logosReflectOptLdflag = "-logos.reflectopt"
)

func logosAddOptFlag(cmd *base.Command) {
	cmd.Flag.Var(optFlag{&settings.CommandLine}, "O", "")
	logosAddExplainFlag(cmd)
}

type optFlag struct{ f *settings.Flags }

func (o optFlag) String() string {
	if o.f == nil {
		return ""
	}
	return o.f.Opt
}

func (o optFlag) Get() any { return o.f.Opt }

func (o optFlag) Set(level string) error {
	o.f.Opt, o.f.OptSet = level, true
	return nil
}

func logosApplyOpt() {
	s := settings.Current()
	if logosSettingsErr != nil {
		base.Fatalf("%v", logosSettingsErr)
	}
	forcedGcflags = append(forcedGcflags, s.Gcflags...)
	logosReflectOptGc = s.ReflectOpt
	if s.ReflectOpt {
		forcedLdflags = append(forcedLdflags, logosReflectOptLdflag)
	}
	logosApplyStripAndWasmData(s)
	logosApplyLoopStride()
	variant := os.Getenv("LOGOSEJECT_IN_VARIANT") != ""
	if !variant {
		if s.GOAMD64 != "" {
			logosSetArchLevel("GOAMD64", s.GOAMD64)
		}
		if s.GOARM64 != "" {
			logosSetArchLevel("GOARM64", s.GOARM64)
		}
	}
	if variant || !s.Logos || (cfg.Goarch != "amd64" && cfg.Goarch != "arm64") {
		return
	}

	// Explicit environment levels leave the corresponding settings field empty.
	// Use the effective level, replacing the architecture tags from startup.
	_, level, _ := cfg.GetArchEnv()
	tags, err := buildcfg.GOGOARCHTags(cfg.Goarch, level)
	if err != nil {
		base.Fatal(err)
	}
	for _, tag := range cfg.BuildContext.ToolTags {
		if !strings.HasPrefix(tag, buildcfg.GOARCH+".") && !strings.HasPrefix(tag, cfg.Goarch+".") {
			tags = append(tags, tag)
		}
	}
	cfg.BuildContext.ToolTags = tags
}

var logosTargetArchEnv []string

func LogosTargetArchEnv() []string {
	if !cfg.Logos {
		return nil
	}
	return settings.Current().TargetArchEnv(cfg.Goarch)
}

func logosSetArchLevel(key, val string) {
	if val == "" {
		return
	}
	if key == "GOAMD64" {
		cfg.GOAMD64 = val
	} else {
		cfg.GOARM64 = val
	}
	os.Setenv(key, val)
	cfgChangedEnv = append(cfgChangedEnv, key+"="+val)
	for i, entry := range logosTargetArchEnv {
		if strings.HasPrefix(entry, key+"=") {
			logosTargetArchEnv[i] = key + "=" + val
			return
		}
	}
	logosTargetArchEnv = append(logosTargetArchEnv, key+"="+val)
}
