// Hy4.1-Flash GGUF builds (AngelSlim/Hy4.1-flash-GGUF) in the app across all 4 GPU vendors (CUDA, HIP, Metal, SYCL):
// IQ2_CH, IQ2_AH, Q4_K_M, 30x512 SWA ring KV (1.70 GiB FP16 / <1.0 GiB Q8_0 @ 128K), DFly2.1, --vision-mode cpu|gpu.
import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { setTimeout } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { build } from 'esbuild';
import {
  isHy4, isHy4Gguf, isHy4Family, isHy4GgufModel,
  hy4VisionShard, hy4VisionMode, withoutHy4Vision, hy4GgufDraftingOff, withoutHy4GgufDrafting,
  hy4StampAutoDefaults, hy4AutoMigrate, hy4SpeedHealth, hy4NormalizeEffort,
  HY4_GGUF_MODELS, HY4_SWA_KV_FP16_128K_GIB, HY4_SWA_KV_Q8_128K_GIB, HY4_TUNING_VERSION, HY41_EFFORTS,
  HY4_CONTEXTS as HY4_SERVER_CONTEXTS, HY4_MAX_CONTEXT, HY4_DEFAULT_PARALLEL, HY4_PARALLEL_CHOICES,
} from '../server/hy4.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { validateNativeSettings } from '../server/native-settings.mjs';
import { createNativeControl } from '../server/native-control.mjs';

const root = join(import.meta.dirname, '..');
const bundle = async entry => {
  const out = await build({ stdin: { contents: `export * from '${entry}';`, resolveDir: root, loader: 'ts' }, bundle: true, write: false, format: 'esm', platform: 'node', loader: { '.json': 'json', '.tsx': 'tsx' }, logLevel: 'silent', banner: { js: "import { createRequire } from 'node:module'; const require = createRequire(import.meta.url);" } });
  const tmp = mkdtempSync(join(tmpdir(), 'strata-hy4-gguf-test-'));
  try { writeFileSync(join(tmp, 'mod.mjs'), out.outputFiles[0].text); return await import(pathToFileURL(join(tmp, 'mod.mjs')).href); } finally { rmSync(tmp, { recursive: true, force: true }); }
};
const src = path => readFileSync(join(root, path), 'utf8');

const strataCfg = { arch: 'hy4flash', exe: 'component:strata-hy4', args: ['--native', 'a.strata', '--engram', 'e.strata', '--max-context', '131072', '--vision', 'v.strata'] };
const ggufCfg = {
  arch: 'hy4-flash',
  exe: 'component:strata-engine',
  args: ['--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '14.5',
    '--vision-shard', 'mmproj-Hy4.1-flash-bf16.gguf', '--vision-mode', 'cpu',
    '--draft', 'dfly2.1', '--draft-model', 'Hy4.1-flash-DFly2.1-Q8_0.gguf', '--draft-max', '5', '--draft-window', 'confidence'],
  env: { STRATA_HY4_FLASH_KV: 'q8_0' },
  parallel: 1,
};

test('both forms of Hy4-Flash are one engine kind for the app: no Flash-Next option reaches either', () => {
  assert.equal(isHy4(strataCfg), true);
  assert.equal(isHy4(ggufCfg), true);
  assert.equal(isHy4Gguf(ggufCfg), true);
  assert.equal(isHy4Gguf(strataCfg), false);
  assert.equal(isHy4({ arch: 'qwen4exp', exe: 'component:strata-engine' }), false);
  assert.equal(isHy4Gguf({ arch: 'inkling2_loop' }), false);
  assert.equal(isHy4Family('hy4-flash'), true);
});

test('the Hy4.1 GGUF builds match Terminal hy4_gguf.py and keep read-only legacy recognition', () => {
  assert.deepEqual(HY4_GGUF_MODELS, ['IQ2_CH', 'IQ2_AH', 'Q4_K_M']);
  assert.equal(isHy4GgufModel('iq2_ch'), true);
  assert.equal(isHy4GgufModel('IQ2_AH'), true);
  assert.equal(isHy4GgufModel('Q4_K_M'), true);
  assert.equal(isHy4GgufModel('Q4_K_M_MTP_Q8_0'), true);
  assert.equal(isHy4GgufModel('SQ-64'), false);
  assert.equal(isHy4GgufModel(undefined), false);
  const python = readFileSync(join(root, '..', '..', 'terminal', 'strata_control', 'hy4_gguf.py'), 'utf8');
  for (const name of HY4_GGUF_MODELS) assert.ok(python.includes(`"${name}"`), name);
});

test('the picture reader of a GGUF build is --vision-shard with --vision-mode cpu|gpu, of a .strata build --vision', () => {
  assert.equal(hy4VisionShard(strataCfg), 'v.strata');
  assert.equal(hy4VisionShard(ggufCfg), 'mmproj-Hy4.1-flash-bf16.gguf');
  assert.equal(hy4VisionMode(ggufCfg), 'cpu');
  assert.equal(hy4VisionShard({ ...ggufCfg, args: ['--native', 'm.gguf'] }), null);
  assert.equal(hy4VisionShard({ arch: 'qwen4exp', args: ['--vision', 'x'] }), null);
  assert.deepEqual(withoutHy4Vision(strataCfg.args), ['--native', 'a.strata', '--engram', 'e.strata', '--max-context', '131072']);
  assert.deepEqual(withoutHy4Vision(ggufCfg.args), [
    '--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '14.5',
    '--draft', 'dfly2.1', '--draft-model', 'Hy4.1-flash-DFly2.1-Q8_0.gguf', '--draft-max', '5', '--draft-window', 'confidence',
  ]);
});

test('Hy4 setup switches built-in MTP off even when the external drafter is selected', () => {
  for (const drafting of ['dfly', 'dfly2.1']) {
    const cfg = { ...ggufCfg, drafting, mtp: false, args: ['--draft', drafting, '--draft-model', 'draft.gguf'] };
    assert.equal(hy4GgufDraftingOff(cfg), false);
    assert.equal(hy4GgufDraftingOff({ ...cfg, drafting: 'off' }), true);
    assert.equal(hy4GgufDraftingOff({ ...cfg, drafting: undefined }), true);
    assert.equal(hy4GgufDraftingOff({ ...cfg, args: ['--draft', drafting, '--draft-model', '--context', '8192'] }), true);
    assert.equal(hy4GgufDraftingOff({ ...cfg, args: ['--draft', 'other', '--draft-model', 'd.gguf'] }), true);
  }
  assert.equal(hy4GgufDraftingOff({ mtp: true, drafting: 'mtp' }), false);
  assert.equal(hy4GgufDraftingOff({ mtp: true, drafting: 'off' }), true);
});

test('drafting off takes DFly2.1 or built-in MTP out cleanly', () => {
  assert.deepEqual(withoutHy4GgufDrafting(ggufCfg.args), [
    '--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--pack', 'p', '--context', '131072', '--expert-vram', '14.5',
    '--vision-shard', 'mmproj-Hy4.1-flash-bf16.gguf', '--vision-mode', 'cpu',
  ]);
  assert.deepEqual(withoutHy4GgufDrafting(['--draft-window', 'fixed', '--context', '8192']), ['--context', '8192']);
  assert.deepEqual(withoutHy4GgufDrafting(['--draft-window', '--session-reuse', '1']), ['--session-reuse', '1']);
  assert.deepEqual(withoutHy4GgufDrafting(['--native', 'm.gguf', '--mtp', '--draft-tokens', '3', '--context', '8192']), ['--native', 'm.gguf', '--context', '8192']);
  assert.deepEqual(withoutHy4GgufDrafting(['--native', 'm.gguf']), ['--native', 'm.gguf']);
});

test('the Models page lists Hy4.1-Flash GGUF builds first (IQ2_CH, IQ2_AH, Q4_K_M) across all 4 vendors and keeps installed legacy .strata read-only', async () => {
  const { nativeCatalogModels, catalogVersionLabel, HY4_CONTEXTS } = await bundle('./src/lib/native-catalog');
  assert.ok(HY4_CONTEXTS.includes(131072) && HY4_CONTEXTS.includes(262144));
  const size = (model, extra = {}) => ({ id: `hy4-flash-${model.toLowerCase()}`, model, about: '', download_gb: 126, ram_needed_gb: 64, experts_gb: 41.4, on_this_pc: null, installed: false, images: true, ...extra });
  const families = [{
    family: 'hy4-flash', title: 'Tencent Hy4.1-Flash', about: '', experimental: false, images: true, sizes: [
      size('Q4_K_M', { format: 'gguf' }),
      size('IQ2_CH', { format: 'gguf' }),
      size('IQ2_AH', { format: 'gguf' }),
      size('SQ-64', { format: 'strata', offered: false, installed: true }),
      size('SQ-96', { format: 'strata', offered: false, installed: false }),
    ],
  }];
  const group = nativeCatalogModels(families).find(g => g.family === 'hy4-flash');
  assert.deepEqual(group.sizes.map(s => s.model), ['IQ2_CH', 'IQ2_AH', 'Q4_K_M', 'SQ-64']);
  const labels = Object.fromEntries(group.sizes.map(s => [s.model, catalogVersionLabel(s)]));
  assert.equal(labels['IQ2_CH'], 'GGUF · Compact');
  assert.equal(labels['IQ2_AH'], 'GGUF · Balanced');
  assert.equal(labels['Q4_K_M'], 'GGUF · Full quality');
  assert.equal(labels['SQ-64'], 'Flagship');
});

test('30x512 SWA ring KV calculator reports 1.70 GiB FP16 and <1.0 GiB Q8_0 at 128K', async () => {
  const { hy4SwaKvGib, versionFit } = await bundle('./src/lib/native-fit');
  assert.equal(hy4SwaKvGib(131072, 'fp16'), HY4_SWA_KV_FP16_128K_GIB);
  assert.equal(hy4SwaKvGib(131072, 'int8'), HY4_SWA_KV_Q8_128K_GIB);
  assert.ok(hy4SwaKvGib(131072, 'int8') < 1.0);
  const hw = { ram_gb: 64, vram_gb: 16, gpus: [{ index: 0, name: 'x', vram_gb: 16, usable: true, vendor: 'amd' }] };
  const v = level => ({ ram_needed_gb: 64, memory_gb: 58.4, fit_gb: 58.4, experts_gb: 41.4, hy4: { mode: 'near_resident_ssd', gguf: true, ram_need_gb: 64, kv_gb: 0.994, fit: { level, suggest: null } } });
  assert.equal(versionFit(v('tight'), hw), 'ssd');
  assert.equal(versionFit(v('ok'), hw), 'fits');
});

test('run-config check accepts Hy4.1-Flash DFly2.1, no_think reasoning_effort, and vision_mode cpu|gpu', () => {
  const cfg = {
    exe: 'component:strata-engine',
    arch: 'hy4-flash',
    model_name: 'hy4-flash-iq2_ch',
    hy4_gguf_build: 'IQ2_CH',
    port: 8095,
    drafting: 'dfly2.1',
    reasoning_effort: 'no_think',
    vision_mode: 'cpu',
    args: ['--native', 'Hy4.1-flash-IQ2_CH-00001-of-00002.gguf', '--context', '131072'],
  };
  const checked = checkRunConfig(JSON.stringify(cfg, null, 2));
  assert.equal(checked.ok, true, JSON.stringify(checked.issues));
  assert.equal(checked.issues.length, 0, JSON.stringify(checked.issues));
});

test('native settings accept the external DFly choices written by Hy4 GGUF setup', () => {
  for (const drafting of ['dfly', 'dfly2.1']) {
    const values = { drafting, mtp: false, env: { STRATA_HY4_FLASH_CPU_WORKERS: '8' } };
    assert.deepEqual(validateNativeSettings(values, ggufCfg), values);
    assert.throws(() => validateNativeSettings(values, { arch: 'qwen4exp' }), /Drafting/);
    assert.throws(() => validateNativeSettings(values), /Drafting/);
  }
  assert.throws(() => validateNativeSettings({ drafting: 'dfly2.10' }, ggufCfg), /Drafting/);
});

test('the host sets up a GGUF build with the engine step, no Qwen draft plan, and a context only when picked', () => {
  const control = src('server/native-control.mjs');
  assert.match(control, /\(!isHy4Family\(args\.family\)\|\|isHy4GgufModel\(args\.model\)\)&&!isInklingFamily/);
  assert.match(control, /args\.contextChosen===true\?\{\}:\{context:undefined\}/);
  assert.match(control, /isHy4Gguf\(readJson\(configFile\)\)\)return null/);
  assert.match(src('server/native-settings.mjs'), /arch==='hy4flash'\|\|arch==='hy4-flash'/);
});

test('Hy4 GGUF Load filters the launch profile only when drafting is off', async t => {
  for (const drafter of ['dfly', 'dfly2.1']) {
    for (const gpu of [[0, 1], [1, 0]]) {
      for (const drafting of ['off', drafter]) {
        await t.test(`${drafter}, drafting ${drafting}, GPUs ${gpu.join(',')}`, async t => {
          const dir = mkdtempSync(join(tmpdir(), 'strata-hy4-load-'));
          const install = join(dir, 'install');
          const data = join(dir, 'host');
          mkdirSync(install);
          mkdirSync(data);
          t.after(() => rmSync(dir, { recursive: true, force: true }));
          const previousInstall = process.env.STRATA_INSTALL_DIR;
          process.env.STRATA_INSTALL_DIR = install;
          t.after(() => {
            if (previousInstall === undefined) delete process.env.STRATA_INSTALL_DIR;
            else process.env.STRATA_INSTALL_DIR = previousInstall;
          });

          const model = 'hy4-flash-iq2_ch';
          const configPath = join(install, 'strata-hy4.json');
          const main = join(install, 'Hy4.1-flash-IQ2_CH.gguf');
          const draft = join(install, 'drafter.gguf');
          writeFileSync(main, 'fixture');
          writeFileSync(draft, 'fixture');
          const baseArgs = ['--native', main, '--context', '8192'];
          const draftArgs = ['--draft', drafter, '--draft-model', draft, '--draft-max', '5'];
          const windowArgs = ['--draft-window', 'fixed'];
          const reuseArgs = ['--session-reuse', '1'];
          const config = {
            exe: 'component:strata-engine', arch: 'hy4-flash', backend: 'cuda',
            tokenizer: join(install, 'tok'), model_name: model, port: 8095, parallel: 1,
            args: [...baseArgs, ...draftArgs, ...windowArgs, ...reuseArgs], args_written: [...baseArgs, ...draftArgs],
            user_args: [...windowArgs, ...reuseArgs], drafting, mtp: false, gpu, gpu_order: 'as_given',
          };
          writeFileSync(configPath, JSON.stringify(config));

          const launches = [];
          const control = {
            control: { dir: join(dir, 'control') }, version: '0.2.44',
            async installedModels() {
              return { install_dir: install, models: [{ id: model, name: model, source_config: configPath,
                context_tokens: 8192, backend: 'cuda', component_status: 'present', missing: [], issue_codes: [] }] };
            },
            async engine() {
              return { usable: true, backend: 'cuda', components_dir: join(dir, 'components'),
                engine: { version: '0.1.96', backend: 'cuda', exe: join(dir, 'strata.exe'), root: dir } };
            },
            async saveProfile(_name, file) { launches.push(JSON.parse(readFileSync(file, 'utf8'))); return {}; },
            async start() { return { ok: true, state: 'ready' }; },
            async stop() { return { ok: true }; },
          };
          const native = createNativeControl({
            control, directory: data,
            hardwareProbe: () => [0, 1].map(index => ({ index, usable: true, vendor: 'nvidia', vram_gb: 24 })),
            fetcher: async () => Response.json({ status: 'ok' }),
            spawnProcess: () => { throw new Error('this fixture uses Control to start'); },
          });
          try {
            await native.refresh(true);
            const { id } = native.operation('load', { model, vision: 'no' });
            let job;
            for (let i = 0; i < 300; i++) {
              job = native.state().jobs.find(job => job.id === id);
              if (job && job.state !== 'running') break;
              await setTimeout(10);
            }
            assert.equal(job?.state, 'done', job?.error);
            assert.equal(launches.length, 1);
            const [launch] = launches;
            const expectedUser = drafting === 'off' ? reuseArgs : [...windowArgs, ...reuseArgs];
            const expectedDraft = drafting === 'off' ? [] : draftArgs;
            assert.deepEqual(launch.args, [...baseArgs, ...expectedDraft, ...expectedUser], 'launch args');
            assert.deepEqual(launch.user_args, expectedUser, 'launch user_args');
            assert.deepEqual(launch.gpu, gpu, 'device order');
            const saved = JSON.parse(readFileSync(configPath, 'utf8'));
            assert.deepEqual(saved.args, config.args, 'saved args');
            assert.deepEqual(saved.user_args, config.user_args, 'saved user choices');
          } finally {
            await native.close();
          }
        });
      }
    }
  }
});

test('the Models page exposes SWA ring KV choices, Image encoder device selector, and RAM warning for Hy4.1 GGUF', () => {
  const models = src('src/components/NativeModels.tsx');
  assert.match(models, /const isGgufSelected = selectedFamily\?\.family === HY4_FAMILY && selectedSize\?\.format === 'gguf'/);
  assert.match(models, /isGgufSelected \? <div className="native-field-grid" data-single><label className="input-field"><span>\{tr\("Context memory"\)\}<\/span><Select ariaLabel=\{tr\("Context memory"\)\} value=\{kv === 'fp16' \? 'fp16' : 'int8'\} options=\{KV_GGUF_CHOICES/);
  assert.match(models, /1\.7 GB at 128K/);
  assert.match(models, /< 1\.0 GB at 128K/);
  assert.match(models, /expert && isGgufSelected && vision !== 'no' \? <Select ariaLabel=\{tr\("Image encoder device"\)\}/);
});

test('pilot 1: hy4StampAutoDefaults & hy4AutoMigrate refresh stale auto-defaults while preserving explicit user_args', () => {
  const stamped = hy4StampAutoDefaults(ggufCfg, ['--vision-mode', 'cpu']);
  assert.equal(stamped.tuning_version, HY4_TUNING_VERSION);
  assert.deepEqual(stamped.user_args, ['--vision-mode', 'cpu']);
  assert.ok(stamped.auto_args.includes('--expert-vram'));
  assert.ok(!stamped.auto_args.includes('--vision-mode'));

  // Up-to-date config is untouched
  assert.equal(hy4AutoMigrate(stamped, ['--expert-vram', '20.0']).migrated, false);

  // Stale config refreshes --expert-vram and --context, but preserves explicit user --vision-mode cpu
  const stale = { ...stamped, tuning_version: 'hy40-legacy' };
  const { config: migrated, migrated: changed } = hy4AutoMigrate(stale, ['--context', '262144', '--expert-vram', '22.5', '--vision-mode', 'gpu']);
  assert.equal(changed, true);
  assert.equal(migrated.tuning_version, HY4_TUNING_VERSION);
  assert.equal(migrated.args[migrated.args.indexOf('--expert-vram') + 1], '22.5');
  assert.equal(migrated.args[migrated.args.indexOf('--context') + 1], '262144');
  assert.equal(migrated.args[migrated.args.indexOf('--vision-mode') + 1], 'cpu');
});

test('Hy4 GGUF migrates the automatic draft window with the drafter and preserves an explicit choice', () => {
  const cfg = hy4StampAutoDefaults(ggufCfg);
  assert.deepEqual(cfg.auto_args.slice(-2), ['--draft-window', 'confidence']);
  const off = hy4AutoMigrate({ ...cfg, tuning_version: 'old' }, []).config;
  assert.ok(!off.args.includes('--draft-window'));
  assert.ok(!off.args.includes('confidence'));

  const pinned = hy4StampAutoDefaults(ggufCfg, ['--draft-window', 'confidence']);
  assert.ok(!pinned.auto_args.includes('--draft-window'));
  const fresh = hy4AutoMigrate({ ...pinned, tuning_version: 'old' }, ['--draft-window', 'fixed']).config;
  assert.deepEqual(fresh.args.slice(-2), ['--draft-window', 'confidence']);
  assert.equal(fresh.args.filter(a => a === '--draft-window').length, 1);
});

test('pilot 2: hy4SpeedHealth formats plain-English bottleneck diagnostics and other-app VRAM pressure warning', () => {
  const healthy = hy4SpeedHealth(ggufCfg, { expert_vram_hit_pct: 92, engram_tier: 'async NVMe', dfly_state: 'on', dfly_speedup: 2.3 });
  assert.equal(healthy.ok, true);
  assert.match(healthy.summary, /VRAM experts: 92% hit/);
  assert.match(healthy.summary, /Engram: async NVMe/);
  assert.match(healthy.summary, /KV: SWA ring 0\.99 GiB Q8_0/);
  assert.match(healthy.summary, /DFly2\.1: ON \(2\.3x\)/);
  assert.match(healthy.summary, /Vision: CPU \(0 VRAM\)/);

  const pressured = hy4SpeedHealth(ggufCfg, { expert_vram_hit_pct: 58, dfly_state: 'backoff', other_apps_vram_gib: 3.4 });
  assert.equal(pressured.ok, false);
  assert.equal(pressured.warnings.length, 1);
  assert.match(pressured.warnings[0], /3\.4 GiB VRAM used by other apps/);
  assert.match(pressured.summary, /DFly2\.1: backoff/);
});

test('delta check: Hy4.1 effort clamping strictly emits high or no_think and quant quality notes are honest', async () => {
  assert.deepEqual(HY41_EFFORTS, ['no_think', 'high']);
  for (const off of ['none', 'off', 'no_think', false]) assert.equal(hy4NormalizeEffort(off), 'no_think');
  for (const on of ['low', 'medium', 'high', 'max', 'xhigh', undefined]) assert.equal(hy4NormalizeEffort(on), 'high');
  const { versionNote, HY4_CONTEXTS, HY4_PARALLEL_CHOICES: UI_PAR } = await bundle('./src/lib/native-catalog');
  assert.match(versionNote('Q4_K_M'), /Closest to BF16/i);
  assert.match(versionNote('IQ2_AH'), /Compact balanced/i);
  assert.match(versionNote('IQ2_CH'), /Compact tier/i);
  // Owner default confirmation: C1 (parallel=1) baseline with opt-in concurrency, full 4K..1M context scale
  assert.equal(HY4_DEFAULT_PARALLEL, 1);
  assert.deepEqual(HY4_PARALLEL_CHOICES, [1, 2, 4, 8]);
  assert.deepEqual([...UI_PAR], [1, 2, 4, 8]);
  assert.equal(HY4_MAX_CONTEXT, 1048576);
  assert.deepEqual(HY4_SERVER_CONTEXTS, [4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576]);
  assert.deepEqual([...HY4_CONTEXTS], [4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576]);
  const settingsSrc = src('src/components/NativeSettings.tsx');
  assert.match(settingsSrc, /isHy4Gguf && f\.id === 'parallel' \? HY4_PARALLEL_CHOICES/);
  assert.match(settingsSrc, /String\(value \?\? parallelDefault \?\? 1\)/);
});
