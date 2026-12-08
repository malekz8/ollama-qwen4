package cmd

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
)

// settingsView is what /settings prints, gathered from the session and the
// server (show, ps and /api/inkling/settings).
type settingsView struct {
	opts     runOptions
	verbose  bool
	host     string
	show     *api.ShowResponse
	running  *api.ProcessModelResponse // nil: not loaded
	ink      *api.InklingSettingsResponse
	inkErr   error
	now      time.Time
	groupArg string // only the groups whose name contains this
}

// showSettings implements /settings [group]: the session, the model's
// parameters, the loaded model and every setting of the server.
func showSettings(ctx context.Context, w io.Writer, opts runOptions, verbose bool, groupArg string) error {
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return err
	}
	v := settingsView{opts: opts, verbose: verbose, host: envconfig.Host().Host, now: time.Now(), groupArg: strings.ToLower(groupArg)}
	if show, err := client.Show(ctx, &api.ShowRequest{Name: opts.Model, Runner: opts.Runner}); err == nil {
		v.show = show
	}
	if ps, err := client.ListRunning(ctx); err == nil {
		for i := range ps.Models {
			if ps.Models[i].Name == opts.Model || ps.Models[i].Model == opts.Model {
				v.running = &ps.Models[i]
			}
		}
	}
	v.ink, v.inkErr = client.InklingSettings(ctx, opts.Model)
	v.print(w)
	return nil
}

func (v settingsView) wants(group string) bool {
	return v.groupArg == "" || strings.Contains(group, v.groupArg)
}

func (v settingsView) print(w io.Writer) {
	row := func(name, value, note string) {
		fmt.Fprintf(w, "  %-16s %-20s %s\n", name, value, note)
	}
	if v.wants("session") {
		o := v.opts
		fmt.Fprintln(w, "Session  (change with /set)")
		row("model", o.Model, "")
		think := "model default"
		if o.Think != nil {
			think = fmt.Sprint(o.Think.Value)
		}
		row("think", think, "/set think [low|medium|high], /set nothink")
		row("hidethinking", onOffStr(o.HideThinking), "")
		row("verbose", onOffStr(v.verbose), "/set verbose, /set quiet")
		row("wordwrap", onOffStr(o.WordWrap), "/set wordwrap, /set nowordwrap")
		row("format", orStr(o.Format, "none"), "/set format json, /set noformat")
		keep := "server default"
		if o.KeepAlive != nil {
			keep = o.KeepAlive.Duration.String()
		}
		row("keepalive", keep, "--keepalive on the command line")
		system := "model default"
		if o.System != "" {
			system = fmt.Sprintf("%q", truncate(o.System, 40))
		}
		row("system", system, "/set system <text>")
		row("messages", fmt.Sprint(len(o.Messages)), "in context; /clear empties it")
		keys := make([]string, 0, len(o.Options))
		for k := range o.Options {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		if len(keys) == 0 {
			row("parameters", "none", "/set parameter <name> <value> (see /? set)")
		}
		for i, k := range keys {
			name := ""
			if i == 0 {
				name = "parameters"
			}
			row(name, fmt.Sprintf("%s %v", k, o.Options[k]), "")
		}
		fmt.Fprintln(w)
	}

	if v.wants("model") {
		fmt.Fprintln(w, "Model")
		if v.show != nil {
			params := strings.TrimSpace(v.show.Parameters)
			if params == "" {
				row("parameters", "none", "from the Modelfile")
			}
			for i, l := range strings.Split(params, "\n") {
				if params == "" {
					break
				}
				name := ""
				if i == 0 {
					name = "parameters"
				}
				row(name, strings.Join(strings.Fields(l), " "), "")
			}
		}
		if r := v.running; r != nil {
			until := "stays loaded"
			if !r.ExpiresAt.IsZero() && r.ExpiresAt.Year() < 2200 {
				until = "unloads in " + r.ExpiresAt.Sub(v.now).Round(time.Second).String()
			}
			row("loaded", format.HumanBytes(r.Size), fmt.Sprintf("context %d, %s", r.ContextLength, until))
		} else {
			row("loaded", "no", "loads on your next message")
		}
		fmt.Fprintln(w)
	}

	if v.inkErr != nil {
		var se api.StatusError
		if errors.As(v.inkErr, &se) && se.StatusCode == http.StatusNotFound {
			fmt.Fprintf(w, "The server at %s has no /api/inkling/settings: it is stock Ollama or an older build of the fork.\n", v.host)
			fmt.Fprintln(w, "The fork's service listens on 127.0.0.1:11435 (OLLAMA_HOST=127.0.0.1:11435 ollama run ...).")
		} else {
			fmt.Fprintf(w, "Couldn't read the server's settings: %v\n", v.inkErr)
		}
		return
	}
	if v.ink.Note != "" {
		fmt.Fprintf(w, "note: %s\n\n", v.ink.Note)
	}
	var groups []string
	for _, s := range v.ink.Settings {
		if !slices.Contains(groups, s.Group) && v.wants(s.Group) {
			groups = append(groups, s.Group)
		}
	}
	for _, g := range groups {
		if g == "service" {
			fmt.Fprintf(w, "Service  (%s)\n", v.host)
		} else if rest, ok := strings.CutPrefix(g, "qwen4 "); ok {
			fmt.Fprintf(w, "Qwen4 %s  (OLLAMA_QWEN4_*)\n", rest)
		} else {
			fmt.Fprintf(w, "Inkling %s  (OLLAMA_INKLING_*)\n", g)
		}
		for _, s := range v.ink.Settings {
			if s.Group != g {
				continue
			}
			name := strings.TrimPrefix(strings.TrimPrefix(s.Name, "OLLAMA_INKLING_"), "OLLAMA_QWEN4_")
			if g == "service" {
				name = strings.TrimPrefix(s.Name, "OLLAMA_")
			}
			value := s.Value
			if s.Source != "default" {
				value += " [" + s.Source + "]"
			}
			note := s.Help
			if s.Default != "" && s.Value != s.Default {
				note += "; default " + s.Default
			}
			if s.Unused != "" {
				note = "(unused: " + s.Unused + ") " + note
			}
			fmt.Fprintf(w, "  %-22s %-24s %s\n", name, value, note)
			if s.Error != "" {
				fmt.Fprintf(w, "  %-22s ! %s (the model will not load)\n", "", s.Error)
			}
		}
		fmt.Fprintln(w)
	}
	if len(groups) > 0 {
		fmt.Fprintln(w, "[env] is set in the service's environment, [model] by the Modelfile, [plan] by plan.json.")
		fmt.Fprintln(w, "Service settings apply when the model loads. To change them, re-run install/install.sh")
		fmt.Fprintln(w, "(PORT, BUDGET_MB, CTX, KV) or edit ~/Library/LaunchAgents/com.locallama.ollama-inkling.plist,")
		fmt.Fprintln(w, "then: launchctl kickstart -k gui/$UID/com.locallama.ollama-inkling")
	}
}

func onOffStr(b bool) string {
	if b {
		return "on"
	}
	return "off"
}

func orStr(s, alt string) string {
	if s == "" {
		return alt
	}
	return s
}

func truncate(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > n {
		return string(r[:n]) + "..."
	}
	return s
}
