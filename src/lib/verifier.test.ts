import test from 'node:test';
import assert from 'node:assert/strict';
import type { RawSourceDocument } from '../types';
import {
  buildTrainingCorpus,
  crossVerifyDocuments,
  detectNumericConflict,
  splitIntoSentences,
} from './verifier';

test('splitIntoSentences filters short noise and keeps complete claims', () => {
  const text =
    'Too short. Solar panels convert sunlight directly into direct current electricity using crystalline silicon wafers. Another detailed renewable sentence explains grid storage batteries for evening demand.';
  const sentences = splitIntoSentences(text);
  assert.equal(sentences.length, 2);
  assert.ok(sentences[0].includes('Solar panels convert'));
});

test('crossVerifyDocuments upgrades matching claims from multiple APIs to verified', () => {
  const docs: RawSourceDocument[] = [
    {
      id: 'd1',
      source: 'wikipedia',
      sourceLabel: 'Wikipedia',
      title: 'Solar Cell',
      url: 'https://en.wikipedia.org/wiki/Solar_cell',
      snippet:
        'Solar photovoltaic panels convert sunlight directly into direct current electricity using silicon semiconductor cells.',
      fetchedAt: new Date().toISOString(),
    },
    {
      id: 'd2',
      source: 'openalex',
      sourceLabel: 'OpenAlex',
      title: 'Silicon PV Review',
      url: 'https://openalex.org/W1234',
      snippet:
        'Silicon semiconductor cells allow solar photovoltaic panels to convert sunlight directly into direct current electricity efficiently.',
      fetchedAt: new Date().toISOString(),
    },
    {
      id: 'd3',
      source: 'arxiv',
      sourceLabel: 'arXiv',
      title: 'Single Paper Note',
      url: 'https://arxiv.org/abs/2501.0001',
      snippet:
        'Perovskite tandem absorbers undergo accelerated humidity testing in controlled environmental laboratories.',
      fetchedAt: new Date().toISOString(),
    },
  ];

  const facts = crossVerifyDocuments(docs, { topic: 'Solar Energy' });
  const verified = facts.find((f) => f.status === 'verified');
  const single = facts.find((f) => f.status === 'single');

  assert.ok(verified, 'Expected a multi-source verified fact');
  assert.equal(verified.distinctSources, 2);
  assert.ok(verified.confidence >= 80);
  assert.equal(verified.approved, true);

  assert.ok(single, 'Expected a single-source uncorroborated fact');
  assert.equal(single.approved, false);
});

test('detectNumericConflict flags divergent percentage figures', () => {
  const note = detectNumericConflict(
    'Solar adoption reached 25% of total national power generation capacity.',
    'Solar adoption reached 68% of total national power generation capacity.'
  );
  assert.ok(note && note.includes('25%'));
});

test('buildTrainingCorpus excludes conflicting facts and collects unique citations', () => {
  const facts = crossVerifyDocuments(
    [
      {
        id: '1',
        source: 'wikipedia',
        sourceLabel: 'Wikipedia',
        title: 'Solar',
        url: 'https://en.wikipedia.org/wiki/Solar',
        snippet: 'Wind turbines convert kinetic energy from moving air currents into clean electrical power.',
        fetchedAt: new Date().toISOString(),
      },
      {
        id: '2',
        source: 'openalex',
        sourceLabel: 'OpenAlex',
        title: 'Wind Power',
        url: 'https://openalex.org/W999',
        snippet: 'Wind turbines convert kinetic energy from moving air currents into clean electrical power reliably.',
        fetchedAt: new Date().toISOString(),
      },
    ],
    { topic: 'Wind' }
  );

  const corpus = buildTrainingCorpus(facts, 70, true);
  assert.equal(corpus.factCount, 1);
  assert.ok(corpus.wordCount >= 10);
  assert.equal(corpus.citations.length, 2);
});
