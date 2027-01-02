/** The chat servers that a channel of a gateway file may name (`gateway.trusted_hosts`). */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { readGatewayConfig } from '../../../src/gateway/config';

const FAR = 'https://chat.example';
const AGENTS = 'agents: {a: {instructions: i, model: m}}\n';
const before = { ...process.env };
let folder: string;
let home: string;
const write = (file: string, text: string) => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
  return file;
};
const trust = (host: string, section = 'gateway') => write(path.join(home, 'config.yaml'), `${section}:\n  trusted_hosts:\n    - "${host}"\n`);
const channel = (setting: string, value: string, platform = 'telegram') =>
  `${AGENTS}channels:\n  chat: {platform: ${platform}, token: "1:a", ${setting}: "${value}"}\n`;
const read = (text: string, where = folder) => readGatewayConfig(write(path.join(where, 'gateway.yaml'), text));

beforeEach(() => {
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'file-channels-'));
  home = path.join(folder, 'home');
  fs.mkdirSync(home);
  Object.assign(process.env, { PRAISONAI_HOME: home, HOME: folder, HOST: 'chat.example', PUBLIC_URL: 'https://bot.example/hook' });
});
afterEach(() => {
  process.env = { ...before };
  fs.rmSync(folder, { recursive: true, force: true });
});

it.each(['telegram', 'slack', 'discord', 'whatsapp'])('the api_url of %s needs a listed host', async (platform) => {
  const text = channel('api_url', FAR, platform);
  await expect(read(text)).rejects.toThrow('channels.chat.api_url: this file sends the chat messages to chat.example, and your own password or token '
    + `goes only to servers that you list. Add chat.example to gateway.trusted_hosts in ${path.join(home, 'config.yaml')}.`);
  trust('chat.example');
  expect((await read(text)).channels.chat).toBeDefined();
});

it.each([
  ['chat.example:443', true], [FAR, true], ['CHAT.example', true],
  ['chat.example:8443', false], ['http://chat.example', false], ['example', false], ['*.example', false],
])('the entry %s: %s', async (entry, allowed) => {
  trust(entry);
  const reading = read(channel('api_url', FAR));
  if (allowed) await expect(reading).resolves.toBeDefined();
  else await expect(reading).rejects.toThrow('gateway.trusted_hosts');
});

it('the lists of model servers and of chat servers are separate', async () => {
  trust('chat.example', 'llm');
  await expect(read(channel('api_url', FAR))).rejects.toThrow('gateway.trusted_hosts');
  trust('chat.example');
  await expect(read(`agents: {a: {instructions: i, model: m, base_url: "${FAR}"}}\n`)).rejects.toThrow('llm.trusted_hosts');
});

it('an IPv6 host is listed with or without brackets', async () => {
  const text = channel('api_url', 'http://[2001:db8::1]');
  await expect(read(text)).rejects.toThrow('Add "[2001:db8::1]" (with the quotes) to gateway.trusted_hosts');
  trust('2001:db8::2');
  await expect(read(text)).rejects.toThrow('gateway.trusted_hosts');
  for (const entry of ['[2001:db8::1]', '2001:db8::1']) {
    trust(entry);
    await expect(read(text)).resolves.toBeDefined();
  }
});

it.each(['https://${HOST}', '${PUBLIC_URL}', '${NOT_SET}', 'https://${HOST}.chat.example', 'https://chat.example/${HOST}', 'http://localhost/${HOST}'])(
  'an api_url is plain text: %s', async (address) => {
    trust('chat.example');
    await expect(read(channel('api_url', address))).rejects.toThrow('channels.chat.api_url: write the server address as plain text. '
      + 'A variable is not filled in here, and a server on another machine needs its host in gateway.trusted_hosts.');
  });

it.each([
  ['https://', 'the server address has no valid host or port'], ['https://chat.example/https://other.example', 'the server address must name one server'],
  ['https://other.example/?https://api.telegram.org', 'must name one server'],
  ['https://chat.example@other.example', 'to other.example'],
])('the address %s: %s', async (address, says) => {
  trust('chat.example');
  await expect(read(channel('api_url', address))).rejects.toThrow(says);
});

it.each([
  'http://localhost:8081', 'http://127.0.0.1:8081', 'http://[::1]:8081', '',
  'https://api.telegram.org', 'https://slack.com/api', 'https://discord.com/api/v10', 'https://graph.facebook.com/v23.0/', 'https://discord.com/api/v9', 'https://graph.facebook.com/v19.0',
  'https://discord.com/api', 'https://graph.facebook.com',
])('the api_url "%s" needs no entry', async (address) => {
  await expect(read(channel('api_url', address))).resolves.toBeDefined();
});

it.each(['https://discord.com/api/webhooks/1/x', 'https://slack.com/api/other', 'http://api.telegram.org', 'https://api.telegram.org.other.example',
  'https://apixtelegram.org', 'https://api.telegramxorg', 'https://slackxcom/api', 'https://discordxcom/api/v10', 'https://graphxfacebook.com/v23.0', 'https://graph.facebookxcom/v23.0'])(
  '%s is not the usual address of a platform', async (address) => {
    await expect(read(channel('api_url', address))).rejects.toThrow('gateway.trusted_hosts');
  });

it.each(['https://bot.example/hook', '${PUBLIC_URL}', 'https://${HOST}/hook', '${HOST}:8443/hook', 'http://${HOST}', 'https://bot.example/$hook'])('the webhook_url %s needs no entry', async (address) => {
  await expect(read(channel('webhook_url', address))).resolves.toBeDefined();
});

it.each(['https://bot.example/${HOST}', 'https://${HOST}.bot.example', 'https://${HOST}@bot.example', 'https://${HOST}/${HOST}'])(
  'a variable in a webhook_url is the whole address or the whole host: %s', async (address) => {
    trust('bot.example');
    await expect(read(channel('webhook_url', address))).rejects.toThrow('channels.chat.webhook_url: write the server address as plain text. '
      + 'A variable can only be the whole address or the whole host.');
  });

it('an included file counts too', async () => {
  write(path.join(folder, 'more.yaml'), channel('api_url', FAR));
  await expect(read('$include: more.yaml\n')).rejects.toThrow('channels.chat.api_url');
});

it.each(['false', '"off"', ''])('a channel with enabled: %s needs no entry, because it is not started', async (off) => {
  const at = (setting: string) => read(`${AGENTS}channels:\n  telegram:\n    enabled: ${off}\n    token: "1:a"\n    ${setting}\n`);
  expect((await at(`api_url: "${FAR}"`)).channels).toEqual({});
  expect((await at('webhook_url: "https://bot.example/${HOST}"')).channels).toEqual({});
});

it.each(['true', '"${NOT_SET}"'])('a channel with enabled: %s needs one', async (on) => {
  await expect(read(`${AGENTS}channels: {telegram: {enabled: ${on}, token: "1:a", api_url: "${FAR}"}}\n`)).rejects.toThrow('gateway.trusted_hosts');
});

it.each(['api_url', 'webhook_url'])('%s is one text, not a map or a list', async (field) => {
  const says = `channels.chat.${field} must be one address, as text.`;
  const block = (value: string) => `${AGENTS}channels:\n  chat: {platform: telegram, token: "1:a", ${field}: ${value}}\n`;
  for (const value of ['{a: "https://bot.example/${HOST}"}', '["https://api.telegram.org"]', '[]']) await expect(read(block(value))).rejects.toThrow(says);
  write(path.join(folder, 'more.yaml'), block('{a: x}'));
  await expect(read(`$include: more.yaml\nchannels: {chat: {${field}: {b: y}}}\n`)).rejects.toThrow(says);
});

it('the file in the user\'s own folder, and settings from code, may name any', async () => {
  await expect(read(channel('api_url', FAR), home)).resolves.toBeDefined();
  await expect(read(channel('api_url', 'https://${HOST}'), path.join(home, 'bots'))).resolves.toBeDefined();
  await expect(readGatewayConfig({ agents: { a: { instructions: 'i', model: 'm' } }, channels: { telegram: { token: '1:a', api_url: FAR } } })).resolves.toBeDefined();
});

it('a file without channels, or with an empty one, is read as before', async () => {
  await expect(read(`${AGENTS}channels:\n`)).resolves.toBeDefined();
  await expect(read(`${AGENTS}channels:\n  telegram:\n`)).rejects.toThrow('channels.telegram has no token');
});
