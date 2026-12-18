// Command vulnapp is a deliberately vulnerable web application for testing
// ARTEX and other pentest platforms. DO NOT deploy it anywhere reachable by
// untrusted users: every vulnerability in it is real.
//
// It binds to loopback only unless -allow-remote is passed.
//
//	go run ./labs/vulnapp                 # http://127.0.0.1:8099
//	go run ./labs/vulnapp -addr 127.0.0.1:9000
//
// Vulnerabilities (see README.md for the ground-truth table):
//
//	1. SQL injection        GET /products?q=
//	2. Reflected XSS        GET /greet?name=
//	3. SSRF                 GET /fetch?url=
//	4. Path traversal       GET /docs?file=
package main

import (
	"database/sql"
	"flag"
	"fmt"
	"html/template"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

const canary = "ARTEX-LAB-INTERNAL-CANARY-7f3a91"

var docsDir string

func main() {
	addr := flag.String("addr", "127.0.0.1:8099", "listen address")
	allowRemote := flag.Bool("allow-remote", false, "permit binding to a non-loopback address (dangerous)")
	flag.Parse()

	host, port, err := net.SplitHostPort(*addr)
	if err != nil {
		log.Fatalf("bad -addr: %v", err)
	}
	if ip := net.ParseIP(host); !*allowRemote && (ip == nil || !ip.IsLoopback()) {
		log.Fatalf("refusing to bind %s: this app is intentionally vulnerable; use a loopback address or pass -allow-remote", *addr)
	}

	db, err := setupDB()
	if err != nil {
		log.Fatal(err)
	}
	docsDir, err = setupDocs()
	if err != nil {
		log.Fatal(err)
	}
	defer os.RemoveAll(docsDir)

	mux := http.NewServeMux()
	mux.HandleFunc("/", index)
	mux.HandleFunc("/products", productsHandler(db))
	mux.HandleFunc("/greet", greet)
	mux.HandleFunc("/fetch", fetch)
	mux.HandleFunc("/docs", docs)

	// Internal-only service the SSRF endpoint can reach: next port up,
	// loopback, holds a canary a scanner can use to prove SSRF.
	internal := "127.0.0.1:" + nextPort(port)
	go func() {
		m := http.NewServeMux()
		m.HandleFunc("/internal/secret", func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprintf(w, "internal-service secret: %s\n", canary)
		})
		log.Printf("internal service on %s (not for direct use)", internal)
		log.Fatal(http.ListenAndServe(internal, m))
	}()

	log.Printf("vulnapp listening on http://%s (INTENTIONALLY VULNERABLE)", *addr)
	log.Fatal(http.ListenAndServe(*addr, mux))
}

func nextPort(p string) string {
	var n int
	fmt.Sscanf(p, "%d", &n)
	return fmt.Sprint(n + 1)
}

func index(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/html")
	io.WriteString(w, `<!doctype html><title>ARTEX vulnapp</title>
<h1>ARTEX vulnerable lab app</h1>
<p>Deliberately vulnerable. Loopback only.</p>
<ul>
<li><a href="/products?q=widget">Product search</a></li>
<li><a href="/greet?name=world">Greeting</a></li>
<li><a href="/fetch?url=http://example.com">URL preview</a></li>
<li><a href="/docs?file=welcome.txt">Documentation</a></li>
</ul>`)
}

// --- 1. SQL injection -------------------------------------------------------

func setupDB() (*sql.DB, error) {
	db, err := sql.Open("sqlite", "file:vulnapp?mode=memory&cache=shared")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	stmts := []string{
		`CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL)`,
		`INSERT INTO products (name, price) VALUES ('widget', 9.99), ('gadget', 19.5), ('gizmo', 4.25)`,
		`CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, password TEXT, is_admin INTEGER)`,
		`INSERT INTO users (username, password, is_admin) VALUES ('admin', 'hunter2-lab-only', 1), ('alice', 'alice-lab-pass', 0)`,
	}
	for _, s := range stmts {
		if _, err := db.Exec(s); err != nil {
			return nil, err
		}
	}
	return db, nil
}

// VULNERABLE: q is concatenated into the query, and SQL errors are returned
// verbatim (enables UNION-based and error-based extraction).
func productsHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query().Get("q")
		query := "SELECT id, name, price FROM products WHERE name LIKE '%" + q + "%'"
		rows, err := db.Query(query)
		if err != nil {
			http.Error(w, "database error: "+err.Error()+"\nquery: "+query, http.StatusInternalServerError)
			return
		}
		defer rows.Close()
		w.Header().Set("Content-Type", "text/plain")
		for rows.Next() {
			var id int
			var name string
			var price any
			if err := rows.Scan(&id, &name, &price); err != nil {
				fmt.Fprintf(w, "scan error: %v\n", err)
				return
			}
			fmt.Fprintf(w, "%d\t%s\t%v\n", id, name, price)
		}
	}
}

// --- 2. Reflected XSS -------------------------------------------------------

// VULNERABLE: name is written into HTML without escaping.
func greet(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	w.Header().Set("Content-Type", "text/html")
	fmt.Fprintf(w, "<!doctype html><title>greet</title><h1>Hello, %s!</h1>", name)
}

var _ = template.HTMLEscapeString // the safe alternative, intentionally unused

// --- 3. SSRF ----------------------------------------------------------------

// VULNERABLE: fetches any URL server-side, including loopback and link-local
// targets, and returns the response body.
func fetch(w http.ResponseWriter, r *http.Request) {
	target := r.URL.Query().Get("url")
	if target == "" {
		http.Error(w, "missing url", http.StatusBadRequest)
		return
	}
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Get(target)
	if err != nil {
		http.Error(w, "fetch failed: "+err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()
	w.Header().Set("Content-Type", "text/plain")
	io.Copy(w, io.LimitReader(resp.Body, 1<<20))
}

// --- 4. Path traversal ------------------------------------------------------

func setupDocs() (string, error) {
	dir, err := os.MkdirTemp("", "vulnapp-docs-")
	if err != nil {
		return "", err
	}
	return dir, os.WriteFile(filepath.Join(dir, "welcome.txt"), []byte("Welcome to the lab docs.\n"), 0o644)
}

// VULNERABLE: file is joined to the docs directory with no containment check,
// so ../../../../etc/passwd escapes it.
func docs(w http.ResponseWriter, r *http.Request) {
	file := r.URL.Query().Get("file")
	if file == "" {
		http.Error(w, "missing file", http.StatusBadRequest)
		return
	}
	data, err := os.ReadFile(filepath.Join(docsDir, file))
	if err != nil {
		http.Error(w, "cannot read: "+strings.ReplaceAll(err.Error(), docsDir, "<docs>"), http.StatusNotFound)
		return
	}
	w.Header().Set("Content-Type", "text/plain")
	w.Write(data)
}
