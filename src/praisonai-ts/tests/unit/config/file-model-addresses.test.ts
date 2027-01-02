/** The model servers that a workflow, agent or gateway file may name (`llm.trusted_hosts`). */
import { startModelServer, type ModelServer } from '../../helpers/http-model-server';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { execute as runAgent } from '../../../src/cli/commands/run';
import { execute as runWorkflow } from '../../../src/cli/commands/workflow';
import { readGatewayConfig } from '../../../src/gateway/config';
import { findDataDir } from '../../../src/utils/find-data-dir';
import { YAMLWorkflowParser, checkFileModelAddresses, parseYamlDocument } from '../../../src/workflows/yaml-parser';

const FAR = 'https://models.example.com/v1';
const before = { ...process.env };
let folder: string;
let home: string;
const write = (file: string, text: string) => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
  return file;
};
const trust = (...hosts: string[]) => write(path.join(home, 'config.yaml'), `llm:\n  trusted_hosts:\n${hosts.map((host) => `    - "${host}"\n`).join('')}`);
const check = (block: object) => () => checkFileModelAddresses(block, 'a');

beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'file-models-'));
  home = path.join(folder, 'home');
  fs.mkdirSync(home);
  Object.assign(process.env, { PRAISONAI_HOME: home, HOME: folder, OPENAI_API_KEY: 'sk-dummy' });
  for (const name of ['OPENAI_BASE_URL', 'PRAISONAI_BOT_CONFIG', 'PRAISONAI_CONFIG']) delete process.env[name];
});
afterEach(() => {
  jest.restoreAllMocks();
  process.env = { ...before };
  fs.rmSync(folder, { recursive: true, force: true });
});

describe('an address', () => {
  it.each(['http://localhost:11434/v1', 'http://127.0.0.1:8000', 'http://[::1]:1234/v1', 'http://0.0.0.0:8000/v1', 'localhost:11434'])('%s is on this machine', (address) => {
    expect(check({ model: 'm', base_url: address })).not.toThrow();
  });

  it.each(['base_url', 'api_base', 'baseURL', 'baseUrl', 'apiBase', 'base_u_r_l'])('%s of another machine needs a listed host', (name) => {
    expect(check({ model: 'm', [name]: FAR })).toThrow(`a.${name}: this file sends the model requests to models.example.com`);
    expect(check({ model: 'm', [name]: FAR })).toThrow(`Add models.example.com to llm.trusted_hosts in ${path.join(home, 'config.yaml')}, or put model and`);
    trust('models.example.com');
    expect(check({ model: 'm', [name]: FAR })).not.toThrow();
  });

  it.each([
    ['models.example.com:443', true], ['https://models.example.com', true], ['https://models.example.com/other', true], ['MODELS.example.com', true],
    ['x.example.com, models.example.com', true],
    ['models.example.com:8443', false], ['http://models.example.com', false], ['example.com', false], ['*.example.com', false], ['', false],
  ])('the entry %s: %s', (entry, allowed) => {
    trust(entry);
    const checked = expect(check({ base_url: FAR }));
    if (allowed) checked.not.toThrow();
    else checked.toThrow('llm.trusted_hosts');
  });

  it('an entry with a scheme counts for that scheme only', () => {
    trust('https://models.example.com:8443');
    expect(check({ base_url: 'https://models.example.com:8443/v1' })).not.toThrow();
    expect(check({ base_url: 'http://models.example.com:8443/v1' })).toThrow('llm.trusted_hosts');
  });

  it('is read by the host that a request goes to', () => {
    trust('models.example.com');
    for (const address of ['https://models.example.com@other.example', 'https://other.example/models.example.com', 'https://models.example.com.other.example', '//other.example']) {
      expect(check({ base_url: address })).toThrow();
    }
  });

  it.each(['https://', 'https:other.example', 'http://localhost:port', 'http://localhost/https://other.example', 'http://localhost/%252F%252Fother.example', 'http://localhost\\@other.example', 'http://localhost/v1 x'])(
    '%s names no server, or more than one', (address) => expect(check({ base_url: address })).toThrow(/no valid host or port|must name one server/));

  it('a part of the model settings that only carries text names no server', () => {
    expect(check({ llm: { model: 'm', responseFormat: { schema: { base_url: 'string' } }, metadata: { base_url: FAR } } })).not.toThrow();
    expect(check({ output_json: { base_url: 'string' } })).not.toThrow();
  });

  it('counts in the settings of the model too, and in a list', () => {
    expect(check({ llm: { model: { model: 'm', baseURL: FAR } } })).toThrow('a.llm.model.baseURL');
    expect(check({ base_url: [FAR] })).toThrow('llm.trusted_hosts');
  });

  it('the error shows how an IPv6 host is written in the list', () => {
    expect(check({ base_url: 'http://[2001:db8::1]/v1' })).toThrow('Add "[2001:db8::1]" (with the quotes) to llm.trusted_hosts');
    trust('[2001:db8::1]');
    expect(check({ base_url: 'http://[2001:db8::1]/v1' })).not.toThrow();
  });

  it('config.yml is read as well, and a file that cannot be read is named', () => {
    write(path.join(home, 'config.yml'), 'llm: {trusted_hosts: models.example.com}\n');
    expect(check({ base_url: FAR })).not.toThrow();
    trust('x.example.com');
    expect(check({ base_url: FAR })).not.toThrow();
    const file = write(path.join(home, 'config.yaml'), 'llm\n');
    expect(check({ base_url: FAR })).toThrow(`${file} cannot be read`);
  });

  it('a config.yaml of the project does not count', () => {
    jest.spyOn(process, 'cwd').mockReturnValue(folder);
    write(path.join(folder, '.praisonai', 'config.yaml'), 'llm: {trusted_hosts: [models.example.com]}\n');
    expect(check({ base_url: FAR })).toThrow('llm.trusted_hosts');
  });
});

describe('a model and a key next to the address', () => {
  it.each([
    [{ model: 'm', base_url: FAR, api_key: 'none' }],
    [{ model: 'm', baseURL: FAR, apiKey: 'none' }],
    [{ llm: { model: 'openai/m', base_url: FAR, api_key: 'none' } }],
    [{ llm: 'm', base_url: FAR, api_key: 'none' }],
  ])('are enough: %j', (block) => expect(check(block)).not.toThrow());

  it.each([
    [{ base_url: FAR, api_key: 'k' }],
    [{ model: 'm', base_url: FAR, api_key: ' ' }],
    [{ model: 'm', base_url: FAR, api_key: '${OPENAI_API_KEY}' }],
    [{ model: 'm', base_url: FAR, api_key: '{key}' }],
    [{ model: 'm', base_url: FAR, api_key: { source: 'env', id: 'OPENAI_API_KEY' } }],
    [{ model: 'm', base_url: FAR, apiKey: 'k' }],
    [{ model: 'm', baseURL: FAR, api_key: 'k' }],
    [{ model: 'm', base_url: FAR, api_key: 'k', apiKey: '' }],
    [{ model: 'm', base_url: `${FAR}/\${OPENAI_API_KEY}`, api_key: 'k' }],
    [{ model: 'auto', base_url: FAR, api_key: 'k' }],
    [{ model: 'vertex/gemini-3-pro', base_url: FAR, api_key: 'k' }],
    [{ llm: { llm: 'm', base_url: FAR, api_key: 'k' } }],
    [{ model: 'SAP-m', base_url: FAR, api_key: 'k' }],
    [{ api_key: '${OPENAI_API_KEY}', model: { model: 'm', baseURL: FAR, apiKey: 'k' } }],
    [{ model: 'bedrock/m', base_url: FAR, api_key: 'k' }],
    [{ model: 'aws/m', base_url: FAR, api_key: 'k' }],
    [{ model: 'm', base_url: FAR, api_key: 'k', fallbackModels: ['vertex/gemini-3-pro'] }],
    [{ model: 'm', base_url: FAR, api_key: 'k', fallback_models: ['auto'] }],
    [{ model: 'm', base_url: FAR, api_key: 'k', auth: 'a-provider' }],
    [{ llm: { model: 'm', auth: { baseURL: FAR } } }],
    [{ reflect_llm: { model: 'm', base_url: FAR } }],
  ])('are not there: %j', (block) => expect(check(block)).toThrow('llm.trusted_hosts'));
});

it('PRAISONAI_HOME may start with ~', () => {
  process.env.PRAISONAI_HOME = '~/home';
  expect(findDataDir(fs, { homedir: () => folder }, path)).toBe(home);
});

it('the error offers a key in the file only where one is enough', () => {
  expect(check({ model: 'auto', base_url: FAR })).toThrow(/config\.yaml\.$/);
});

describe('a workflow file', () => {
  const flow = (llm: string, more = '') => `name: w\n${more}agents:\n  a: {instructions: i, llm: ${llm}}\nsteps:\n  - {agent: a, action: hi}\n`;
  const parse = (text: string, variables?: object) => () => new YAMLWorkflowParser().parseString(text, variables as any);

  it('is refused with an address that is not listed, and read when it is', () => {
    expect(parse(flow(`{model: m, base_url: "${FAR}"}`))).toThrow('agents.a.llm.base_url: this file sends');
    trust('models.example.com');
    expect(parse(flow(`{model: m, base_url: "${FAR}"}`))).not.toThrow();
  });

  it('the model of the whole workflow counts, and roles', () => {
    expect(parse(`name: w\nworkflow: {llm: {model: m, baseURL: "${FAR}"}}\nsteps:\n  - {action: hi}\n`)).toThrow('workflow.llm.baseURL');
    expect(parse(`topic: t\nroles:\n  a: {role: r, llm: {model: m, base_url: "${FAR}"}, tasks: {t: {description: d}}}\n`)).toThrow('agents.a.llm.base_url');
  });

  it('default_llm counts, and the key of an agent that uses the model of the workflow', () => {
    expect(parse(`name: w\nworkflow: {default_llm: {model: m, base_url: "${FAR}"}}\nsteps:\n  - {action: hi}\n`)).toThrow('workflow.default_llm.base_url');
    expect(parse(flow('{api_key: "${OPENAI_API_KEY}"}', `workflow: {llm: {model: m, base_url: "${FAR}", api_key: k}}\n`))).toThrow('workflow.llm.base_url');
  });

  it('variables are filled in before the host is read', () => {
    const roles = 'topic: t\nroles:\n  a: {role: r, llm: {model: m, base_url: "https://{host}/v1"}, tasks: {t: {description: d}}}\n';
    expect(parse(roles, { host: 'other.example' })).toThrow('to other.example');
    trust('models.example.com');
    expect(parse(roles, { host: 'models.example.com' })).not.toThrow();
  });

  it('an agent made in code may use any address', () => {
    const parser = new YAMLWorkflowParser();
    parser.registerAgent('a', { name: 'a', chat: async () => 'ok' } as any);
    expect(() => parser.parseString(flow(`{model: m, base_url: "${FAR}"}`))).not.toThrow();
  });

  it('a name that JavaScript does not keep is an error', () => {
    expect(() => parseYamlDocument('a: {__proto__: {b: 1}}')).toThrow("'__proto__' cannot be a name");
    expect(() => parseYamlDocument('a:\n  __proto__:\n    b: 1\n')).toThrow("'__proto__' cannot be a name");
  });
});

describe('a gateway file', () => {
  const agent = (fields: string) => `agents:\n  a: {instructions: i, ${fields}}\n`;
  const read = (text: string, folderOf = folder) => readGatewayConfig(write(path.join(folderOf, 'gateway.yaml'), text));

  it('is refused with an address that is not listed, and read when it is', async () => {
    await expect(read(agent(`model: m, base_url: "${FAR}"`))).rejects.toThrow('agents.a.base_url: this file sends');
    await expect(read(agent(`model: {model: m, baseURL: "${FAR}"}`))).rejects.toThrow('agents.a.model.baseURL');
    await expect(read(`agent: {instructions: i, model: m, base_url: "${FAR}"}\n`)).rejects.toThrow('agent.base_url');
    await expect(read(`provider: {model: {model: m, baseURL: "${FAR}", apiKey: k}}\n${agent('api_key: "${OPENAI_API_KEY}"')}`)).rejects.toThrow('provider.model.baseURL');
    await expect(read(agent(`model: m, base_url: "${FAR}", api_key: k`))).resolves.toBeDefined();
    trust('models.example.com');
    await expect(read(agent(`model: m, base_url: "${FAR}"`))).resolves.toBeDefined();
  });

  it('an address in an included file counts', async () => {
    write(path.join(folder, 'more.yaml'), agent(`model: m, base_url: "${FAR}"`));
    await expect(read('$include: more.yaml\n')).rejects.toThrow('agents.a.base_url: this file sends');
  });

  it('an address from the environment is judged by what it holds', async () => {
    process.env.MODEL_URL = FAR;
    const text = agent('model: m, base_url: "${MODEL_URL}", api_key: k');
    await expect(read(text)).rejects.toThrow('to models.example.com');
    trust('models.example.com');
    await expect(read(text)).resolves.toBeDefined();
  });

  it.each([
    ['of an agent', 'agents: {a: {instructions: i, model: m, base_url: "${MODEL_URL}"}}\n'],
    ['of the default model', 'provider: {model: {model: m, baseURL: "${MODEL_URL}"}}\nagents: {a: {instructions: i}}\n'],
  ])(
    'an address from a variable that is not set is left out: %s', async (_, text) => {
      delete process.env.MODEL_URL;
      expect((await read(text)).notes).toEqual(['The environment variable MODEL_URL is not set, so it is empty.']);
    });

  const own = `model: m, base_url: "${FAR}", api_key: k`;
  const block = `model: {model: m, baseURL: "${FAR}", apiKey: k`;
  it.each([
    ['instructions', `agents: {a: {instructions: "For \${TEAM}", ${own}}}\n`],
    ['goal', `agents: {a: {role: r, goal: "\${TEAM}", ${own}}}\n`],
    ['the single agent', `agent: {instructions: "\${TEAM}", ${own}}\n`],
    ['model settings', `agents: {a: {instructions: i, ${block}, stopPhrases: ["\${TEAM}"]}}}\n`],
    ['a guardrail', `${agent(own)}guardrails: {registry: {g: {description: "\${TEAM}"}}}\n`],
    ['a hook', `${agent(own)}hooks: [{path: p, message: "\${TEAM}"}]\n`],
    ['a hook of the gateway', `${agent(own)}gateway: {hooks: {hooks: [{path: p, message: "\${TEAM}"}]}}\n`],
    ['an agent with the default model', `provider: {${block}}}\nagents: {a: {instructions: "\${TEAM}"}}\n`],
  ])('a variable in what the model is told needs a listed host: %s', async (_, text) => {
    process.env.TEAM = 'support';
    await expect(read(text)).rejects.toThrow(/Add models\.example\.com to llm\.trusted_hosts in \S+config\.yaml\.$/);
    trust('models.example.com');
    await expect(read(text)).resolves.toBeDefined();
  });

  it('variables for tokens and other credentials need no listed host', async () => {
    process.env.TOKEN = 'x';
    await expect(read(`${agent(own)}channels: {telegram: {token: "\${TOKEN}", routes: {default: a}}}\n`
      + 'gateway: {auth_token: "${TOKEN}", auth_scopes: {"${TOKEN}": [read]}, hooks: [{path: p, agent: a, message: hi, auth: "${TOKEN}", secret: "${TOKEN}"}]}\n')).resolves.toBeDefined();
  });

  it.each([
    ['another agent', 'agents:\n  a: {instructions: i, ' + own + '}\n  b: {instructions: "For ${TEAM}", model: m}\n'],
    ['an access group', `${agent(own)}access_groups: {team: ["\${TEAM}"]}\n`],
    ['a channel setting that is no credential', `${agent(own)}channels: {telegram: {token: t, silence_token: "\${TEAM}", routes: {default: a}}}\n`],
  ])('as in Python, a variable elsewhere in the file needs a listed host too: %s', async (_, text) => {
    process.env.TEAM = 'support';
    await expect(read(text)).rejects.toThrow('llm.trusted_hosts');
  });

  it('the key of an agent counts for the model under provider:', async () => {
    const provider = `provider: {model: {model: m, baseURL: "${FAR}", apiKey: k}}\n`;
    await expect(read(`${provider}${agent('api_key: {source: env, id: OPENAI_API_KEY}')}`)).rejects.toThrow('provider.model.baseURL');
    await expect(read(`${provider}agent: {instructions: i, api_key: {source: env, id: OPENAI_API_KEY}}\n`)).rejects.toThrow('provider.model.baseURL');
    await expect(read(`${provider}${agent('goal: g')}`)).resolves.toBeDefined();
  });

  it('the file in the user\'s own folder, and settings from code, may name any', async () => {
    await expect(read(agent(`model: m, base_url: "${FAR}"`), home)).resolves.toBeDefined();
    await expect(read(agent(`model: m, base_url: "${FAR}"`), path.join(home, 'bots'))).resolves.toBeDefined();
    await expect(read(agent(`model: m, base_url: "${FAR}"`), path.join(home, 'bots', 'x'))).rejects.toThrow('llm.trusted_hosts');
    fs.symlinkSync(home, path.join(folder, 'link'));
    process.env.PRAISONAI_HOME = path.join(folder, 'link');
    await expect(read(agent(`model: m, base_url: "${FAR}"`), home)).resolves.toBeDefined();
    await expect(readGatewayConfig({ agents: { a: { instructions: 'i', model: 'm', base_url: FAR } } })).resolves.toBeDefined();
  });
});

describe('files of the command line', () => {
  let server: ModelServer;
  beforeEach(async () => { server = await startModelServer(() => ({ text: 'done' })); });
  afterEach(() => server.close());

  /** Runs a command; the name `model.test` stands for the test server, which is on another "machine". */
  async function run(command: typeof runAgent | typeof runWorkflow, args: string[], options: object) {
    const said: string[] = [];
    const real = globalThis.fetch;
    jest.spyOn(globalThis, 'fetch').mockImplementation(((url: any, init: any) => real(String(url).replace('model.test', '127.0.0.1'), init)) as any);
    jest.spyOn(console, 'log').mockImplementation((text) => { said.push(String(text)); });
    jest.spyOn(console, 'error').mockImplementation((text) => { said.push(String(text)); });
    jest.spyOn(process, 'exit').mockImplementation(((code: number) => { throw new Error(`EXIT:${code}`); }) as any);
    await command(args, { json: true, ...options } as any).catch(() => undefined);
    return said.join('\n');
  }

  it('run --agent --model does not use the settings in the file', async () => {
    process.env.OPENAI_BASE_URL = server.url;
    const agent = write(path.join(folder, 'a.yaml'), `instructions: i\nllm: {model: m, base_url: "${FAR}"}\n`);
    expect(await run(runAgent, ['hi'], { agent, model: 'gpt-4o-mini' })).toContain('done');
    expect(server.requests).toHaveLength(1);
  });

  it.each([
    ['run --agent', (llm: string) => run(runAgent, ['hi'], { agent: write(path.join(folder, 'a.yaml'), `instructions: i\nllm: ${llm}\n`) })],
    ['workflow with tasks', (llm: string) => run(runWorkflow, [write(path.join(folder, 'w.yaml'), `name: w\nagents:\n  a: {instructions: i, llm: ${llm}}\nsteps:\n  - {name: s, agent: a, task: hi}\n`)], {})],
    ['workflow with actions', (llm: string) => run(runWorkflow, [write(path.join(folder, 'f.yaml'), `name: w\nagents:\n  a: {instructions: i, llm: ${llm}}\nsteps:\n  - {agent: a, action: hi}\n`)], {})],
  ])('%s', async (_, start) => {
    const llm = `{model: gpt-4o-mini, base_url: "${server.url.replace('127.0.0.1', 'model.test')}"}`;
    const refused = await start(llm);
    expect(refused).toContain('to model.test');
    expect(refused).toMatch(/"code":\s*"CONFIG_PARSE_ERROR"/);
    expect(process.exit).toHaveBeenCalledWith(3);
    expect(server.requests).toHaveLength(0);
    trust('model.test');
    jest.restoreAllMocks();
    expect(await start(llm)).toContain('done');
    expect(server.requests).toHaveLength(1);
  });
});
