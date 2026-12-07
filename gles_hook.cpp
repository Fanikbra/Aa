// libauragl.so - OpenGL ES variant of the AURA AA hook for libUE4.so (aarch64 Android).
//
// libUE4.so imports eglSwapBuffers from libEGL.so through the PLT/GOT. After libUE4.so is loaded and relocated we
// overwrite that GOT slot with HookSwap(). Right before the real swap we make a PRIVATE EGL context current on the
// same window surface (so UE's cached GL state is never touched), copy the finished back buffer into a texture, draw
// it back with the AURA shader (PPSSPP GLSL ES 1.00, unchanged), and make UE's context current again.
//
// Loading: System.loadLibrary("auragl") right AFTER System.loadLibrary("UE4") (smali), or have it loaded earlier
// (patchelf --add-needed) - then a watcher thread waits until libUE4.so is fully loaded and patches it.
//
// Untested skeleton: written against the EGL/GLES3 specs, not yet run on a device.
#include <EGL/egl.h>
#include <GLES3/gl3.h>
#include <android/log.h>
#include <elf.h>
#include <link.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "gles_shaders.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "AuraGL", __VA_ARGS__)
#ifndef R_AARCH64_ABS64
#define R_AARCH64_ABS64 257
#define R_AARCH64_GLOB_DAT 1025
#define R_AARCH64_JUMP_SLOT 1026
#endif

// ---------------------------------------------------------------------------------------------------------------
// Config: /sdcard/Android/data/<package>/files/aura.cfg  (enable, strength, quality 1..4, sharpness, debug)
// ---------------------------------------------------------------------------------------------------------------
static struct { bool enable = true; float strength = 1.f, quality = 3.f, sharp = 0.4f, debug = 0.f; bool pass = false, fin = false; } g_cfg;

static void LoadConfig() {
  char pkg[256] = {0};
  if (FILE* f = fopen("/proc/self/cmdline", "r")) { size_t n = fread(pkg, 1, sizeof(pkg) - 1, f); pkg[n] = 0; fclose(f); }
  if (char* c = strchr(pkg, ':')) *c = 0;
  char path[512]; snprintf(path, sizeof(path), "/sdcard/Android/data/%s/files/aura.cfg", pkg);
  FILE* f = fopen(path, "r"); if (!f) return;
  char line[128];
  while (fgets(line, sizeof(line), f)) {
    char* eq = strchr(line, '='); if (!eq) continue; *eq = 0; float v = (float)atof(eq + 1);
    if (!strcmp(line, "enable")) g_cfg.enable = v != 0.f;
    else if (!strcmp(line, "strength")) g_cfg.strength = v;
    else if (!strcmp(line, "quality")) g_cfg.quality = v < 1.f ? 1.f : (v > 4.f ? 4.f : v);
    else if (!strcmp(line, "sharpness")) g_cfg.sharp = v;
    else if (!strcmp(line, "debug")) g_cfg.debug = v;
    else if (!strcmp(line, "passthrough")) g_cfg.pass = v != 0.f;   // plain copy, no AA: tests the hook path alone
    else if (!strcmp(line, "finish")) g_cfg.fin = v != 0.f;         // glFinish() before switching context
  }
  fclose(f);
}

// ---------------------------------------------------------------------------------------------------------------
// The AA pass (runs in our own EGL context, so no UE state needs saving / restoring)
// ---------------------------------------------------------------------------------------------------------------
typedef EGLBoolean (*PFN_swap)(EGLDisplay, EGLSurface);
static PFN_swap g_realSwap;
static EGLDisplay g_dpy = EGL_NO_DISPLAY;
static EGLContext g_ctx = EGL_NO_CONTEXT;
static bool g_res;                       // GL objects created (in g_ctx)
static GLuint g_prog, g_progCopy, g_vao, g_vbo, g_tex;
static GLint g_uTexel, g_uPixel, g_uSetting, g_uSampler;
static int g_texW, g_texH;
static unsigned g_frame, g_failures;
static bool g_loggedActive;

static const char kCopyFsh[] = "#ifdef GL_ES\nprecision highp float;\n#endif\nvarying vec2 v_texcoord0;\nuniform sampler2D sampler0;\nvoid main() { gl_FragColor = texture2D(sampler0, v_texcoord0); }\n";

static GLuint Compile(GLenum type, const char* src) {
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr); glCompileShader(s);
  GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) { char log[2048] = {0}; glGetShaderInfoLog(s, sizeof(log) - 1, nullptr, log); LOG("shader compile failed: %s", log); glDeleteShader(s); return 0; }
  return s;
}

static bool InitResources() {
  GLuint vs = Compile(GL_VERTEX_SHADER, kAuraVsh), fs = Compile(GL_FRAGMENT_SHADER, kAuraFsh);
  if (!vs || !fs) return false;
  g_prog = glCreateProgram();
  glAttachShader(g_prog, vs); glAttachShader(g_prog, fs);
  glBindAttribLocation(g_prog, 0, "a_position"); glBindAttribLocation(g_prog, 1, "a_texcoord0");
  glLinkProgram(g_prog);
  glDeleteShader(vs); glDeleteShader(fs);
  GLint ok = 0; glGetProgramiv(g_prog, GL_LINK_STATUS, &ok);
  if (!ok) { char log[2048] = {0}; glGetProgramInfoLog(g_prog, sizeof(log) - 1, nullptr, log); LOG("link failed: %s", log); return false; }
  {
    GLuint cvs = Compile(GL_VERTEX_SHADER, kAuraVsh), cfs = Compile(GL_FRAGMENT_SHADER, kCopyFsh);
    if (cvs && cfs) {
      g_progCopy = glCreateProgram();
      glAttachShader(g_progCopy, cvs); glAttachShader(g_progCopy, cfs);
      glBindAttribLocation(g_progCopy, 0, "a_position"); glBindAttribLocation(g_progCopy, 1, "a_texcoord0");
      glLinkProgram(g_progCopy);
      GLint cok = 0; glGetProgramiv(g_progCopy, GL_LINK_STATUS, &cok);
      if (!cok) { glDeleteProgram(g_progCopy); g_progCopy = 0; }
    }
    if (cvs) glDeleteShader(cvs);
    if (cfs) glDeleteShader(cfs);
  }
  g_uSampler = glGetUniformLocation(g_prog, "sampler0");
  g_uTexel = glGetUniformLocation(g_prog, "u_texelDelta");
  g_uPixel = glGetUniformLocation(g_prog, "u_pixelDelta");
  g_uSetting = glGetUniformLocation(g_prog, "u_setting");
  // one big triangle: vec4 position + vec2 texcoord, uv = pos * 0.5 + 0.5 (GL origin, no flip needed)
  static const float tri[] = {-1.f, -1.f, 0.f, 1.f, 0.f, 0.f,
                               3.f, -1.f, 0.f, 1.f, 2.f, 0.f,
                              -1.f,  3.f, 0.f, 1.f, 0.f, 2.f};
  glGenVertexArrays(1, &g_vao); glBindVertexArray(g_vao);
  glGenBuffers(1, &g_vbo); glBindBuffer(GL_ARRAY_BUFFER, g_vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(tri), tri, GL_STATIC_DRAW);
  glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 24, (const void*)0);  glEnableVertexAttribArray(0);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 24, (const void*)16); glEnableVertexAttribArray(1);
  glDisable(GL_DITHER); glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST); glDisable(GL_CULL_FACE); glDisable(GL_SCISSOR_TEST);
  return glGetError() == GL_NO_ERROR;
}

static bool EnsureTexture(int w, int h) {
  if (g_tex && w == g_texW && h == g_texH) return true;
  if (g_tex) glDeleteTextures(1, &g_tex);
  glGenTextures(1, &g_tex); glBindTexture(GL_TEXTURE_2D, g_tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGB8, w, h);   // RGB8: copyable from RGB565 / RGBA8 back buffers
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  g_texW = w; g_texH = h;
  return glGetError() == GL_NO_ERROR;
}

static bool DrawAA(int w, int h) {
  if (!g_res) { if (!InitResources()) return false; g_res = true; LOG("shader ready"); }
  if (!EnsureTexture(w, h)) return false;
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glReadBuffer(GL_BACK);
  glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, g_tex);
  glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);   // back buffer -> texture
  glViewport(0, 0, w, h);
  if (g_cfg.pass && g_progCopy) {
    glUseProgram(g_progCopy);
    glUniform1i(glGetUniformLocation(g_progCopy, "sampler0"), 0);
    glBindVertexArray(g_vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    GLenum pe = glGetError();
    if (pe != GL_NO_ERROR) { LOG("GL error 0x%x in copy pass", pe); return false; }
    return true;
  }
  glUseProgram(g_prog);
  glUniform1i(g_uSampler, 0);
  glUniform2f(g_uTexel, 1.f / (float)w, 1.f / (float)h);
  glUniform2f(g_uPixel, 1.f / (float)w, 1.f / (float)h);
  glUniform4f(g_uSetting, g_cfg.strength, g_cfg.quality, g_cfg.debug, g_cfg.sharp);
  glBindVertexArray(g_vao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  GLenum e = glGetError();
  if (e != GL_NO_ERROR) { LOG("GL error 0x%x in AA pass", e); return false; }
  return true;
}

static bool EnsureContext(EGLDisplay dpy, EGLContext ue) {
  if (g_ctx != EGL_NO_CONTEXT && g_dpy == dpy) return true;
  EGLint cfgId = 0; EGLConfig cfg; EGLint n = 0;
  if (!eglQueryContext(dpy, ue, EGL_CONFIG_ID, &cfgId)) return false;
  const EGLint ca[] = {EGL_CONFIG_ID, cfgId, EGL_NONE};
  if (!eglChooseConfig(dpy, ca, &cfg, 1, &n) || n < 1) return false;
  const EGLint ctxa[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  g_ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxa);
  if (g_ctx == EGL_NO_CONTEXT) { LOG("eglCreateContext failed: 0x%x", eglGetError()); return false; }
  g_dpy = dpy; g_res = false; g_tex = 0;
  LOG("private GLES3 context created (config %d)", cfgId);
  return true;
}

static void RunPass(EGLDisplay dpy, EGLSurface surf) {
  if ((++g_frame % 120) == 0) LoadConfig();
  if (!g_cfg.enable || g_cfg.strength <= 0.001f || g_failures >= 5) return;
  EGLContext ue = eglGetCurrentContext();
  if (ue == EGL_NO_CONTEXT || ue == g_ctx) return;
  EGLSurface drawS = eglGetCurrentSurface(EGL_DRAW), readS = eglGetCurrentSurface(EGL_READ);
  if (drawS != surf) return;
  EGLint w = 0, h = 0; eglQuerySurface(dpy, surf, EGL_WIDTH, &w); eglQuerySurface(dpy, surf, EGL_HEIGHT, &h);
  if (w <= 0 || h <= 0) return;
  if (!EnsureContext(dpy, ue)) { g_failures++; return; }

  if (g_cfg.fin) glFinish(); else glFlush();              // submit UE's frame (eglMakeCurrent also flushes)
  if (!eglMakeCurrent(dpy, surf, surf, g_ctx)) {
    LOG("eglMakeCurrent(private) failed: 0x%x", eglGetError()); g_failures++;
    eglMakeCurrent(dpy, drawS, readS, ue); return;
  }
  bool ok = DrawAA(w, h);
  if (!eglMakeCurrent(dpy, drawS, readS, ue)) LOG("FATAL: could not restore UE context: 0x%x", eglGetError());
  if (!ok) { g_failures++; LOG("AA pass failed (%u/5)", g_failures); }
  else if (!g_loggedActive) { g_loggedActive = true; LOG("AA active %dx%d", w, h); }
}

static EGLBoolean HookSwap(EGLDisplay dpy, EGLSurface surf) {
  RunPass(dpy, surf);
  return g_realSwap(dpy, surf);
}

// ---------------------------------------------------------------------------------------------------------------
// GOT patching: find eglSwapBuffers relocations in libUE4.so and point them at HookSwap
// ---------------------------------------------------------------------------------------------------------------
struct FindCtx { uintptr_t bias = 0; const Elf64_Phdr* ph = nullptr; int phnum = 0; bool found = false; };

static int PhdrCb(dl_phdr_info* info, size_t, void* data) {
  auto* c = (FindCtx*)data;
  const char* nm = info->dlpi_name; size_t n = nm ? strlen(nm) : 0;
  if (n >= 9 && !strcmp(nm + n - 9, "libUE4.so")) { c->bias = info->dlpi_addr; c->ph = info->dlpi_phdr; c->phnum = info->dlpi_phnum; c->found = true; return 1; }
  return 0;
}

// returns true when libUE4.so was found (patched or not) so the caller can stop waiting
static bool TryPatch() {
  FindCtx c; dl_iterate_phdr(PhdrCb, &c);   // takes the linker lock: never sees a half-loaded library
  if (!c.found) return false;
  const Elf64_Dyn* dyn = nullptr; uintptr_t relroLo = 0, relroHi = 0;
  for (int i = 0; i < c.phnum; i++) {
    if (c.ph[i].p_type == PT_DYNAMIC) dyn = (const Elf64_Dyn*)(c.bias + c.ph[i].p_vaddr);
    if (c.ph[i].p_type == PT_GNU_RELRO) { relroLo = c.bias + c.ph[i].p_vaddr; relroHi = relroLo + c.ph[i].p_memsz; }
  }
  if (!dyn) { LOG("libUE4.so has no PT_DYNAMIC"); return true; }
  auto R = [&](uint64_t p) -> uintptr_t { return p >= c.bias ? (uintptr_t)p : c.bias + (uintptr_t)p; };  // bionic keeps d_ptr unrelocated
  const Elf64_Sym* symtab = nullptr; const char* strtab = nullptr;
  const Elf64_Rela *jmprel = nullptr, *rela = nullptr; size_t pltsz = 0, relasz = 0;
  for (const Elf64_Dyn* d = dyn; d->d_tag != DT_NULL; d++) {
    switch (d->d_tag) {
      case DT_SYMTAB: symtab = (const Elf64_Sym*)R(d->d_un.d_ptr); break;
      case DT_STRTAB: strtab = (const char*)R(d->d_un.d_ptr); break;
      case DT_JMPREL: jmprel = (const Elf64_Rela*)R(d->d_un.d_ptr); break;
      case DT_PLTRELSZ: pltsz = d->d_un.d_val; break;
      case DT_RELA: rela = (const Elf64_Rela*)R(d->d_un.d_ptr); break;
      case DT_RELASZ: relasz = d->d_un.d_val; break;
    }
  }
  if (!symtab || !strtab) { LOG("no symtab/strtab"); return true; }
  const long pg = sysconf(_SC_PAGESIZE);
  int patched = 0;
  auto scan = [&](const Elf64_Rela* r, size_t bytes) {
    for (size_t i = 0; i < bytes / sizeof(Elf64_Rela); i++) {
      uint32_t type = ELF64_R_TYPE(r[i].r_info), sym = ELF64_R_SYM(r[i].r_info);
      if (!sym || (type != R_AARCH64_JUMP_SLOT && type != R_AARCH64_GLOB_DAT && type != R_AARCH64_ABS64)) continue;
      if (strcmp(strtab + symtab[sym].st_name, "eglSwapBuffers") != 0) continue;
      void** slot = (void**)(c.bias + r[i].r_offset);
      if (*slot == (void*)&HookSwap) { patched++; continue; }
      if (!g_realSwap) g_realSwap = (PFN_swap)*slot;
      uintptr_t page = (uintptr_t)slot & ~(uintptr_t)(pg - 1);
      if (mprotect((void*)page, pg, PROT_READ | PROT_WRITE) != 0) { LOG("mprotect failed"); continue; }
      *slot = (void*)&HookSwap;
      if ((uintptr_t)slot >= relroLo && (uintptr_t)slot < relroHi) mprotect((void*)page, pg, PROT_READ);
      patched++;
    }
  };
  if (jmprel) scan(jmprel, pltsz);
  if (rela) scan(rela, relasz);
  if (!patched) LOG("eglSwapBuffers relocation not found in libUE4.so");
  else LOG("hooked eglSwapBuffers (%d slot(s)), real=%p", patched, (void*)g_realSwap);
  return true;
}

static void* Watcher(void*) {
  for (int i = 0; i < 3000; i++) { if (TryPatch()) return nullptr; usleep(20000); }   // up to 60 s
  LOG("libUE4.so never appeared");
  return nullptr;
}

__attribute__((constructor)) static void AuraInit() {
  LoadConfig();
  if (!TryPatch()) { pthread_t t; if (pthread_create(&t, nullptr, Watcher, nullptr) == 0) pthread_detach(t); }
}
