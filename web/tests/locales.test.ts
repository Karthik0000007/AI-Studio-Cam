import { execFileSync } from 'node:child_process'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import ts from 'typescript'
import { describe, expect, test } from 'vitest'
import en from '../locales/en.json'
import ja from '../locales/ja.json'

const placeholders = (text: string) =>
  [...text.matchAll(/\{(\w+)\}/g)].map((found) => found[1]).sort()

describe('translations', () => {
  test('both languages have the same messages', () => {
    expect(Object.keys(ja).sort()).toEqual(Object.keys(en).sort())
  })

  test('no message is empty and placeholders match', () => {
    for (const [key, text] of Object.entries(en)) {
      const translated = (ja as Record<string, string>)[key] ?? ''
      expect(text.trim(), key).not.toBe('')
      expect(translated.trim(), key).not.toBe('')
      expect(placeholders(translated), key).toEqual(placeholders(text))
    }
  })
})

/** Text that a person would read but that does not come from a locale file. */
export function hardCodedText(name: string, source: string): string[] {
  const file = ts.createSourceFile(name, source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX)
  const visible = new Set([
    'alt',
    'title',
    'placeholder',
    'label',
    'aria-label',
    'aria-description',
  ])
  const found: string[] = []
  const check = (text: string) => {
    if (/\p{L}/u.test(text)) found.push(`${name}: ${text.trim()}`)
  }
  const checkExpression = (node: ts.Node) => {
    if (ts.isStringLiteralLike(node)) check(node.text)
    else if (ts.isTemplateExpression(node)) {
      check(node.head.text)
      for (const span of node.templateSpans) check(span.literal.text)
    } else if (ts.isConditionalExpression(node)) {
      checkExpression(node.whenTrue)
      checkExpression(node.whenFalse)
    } else if (ts.isBinaryExpression(node)) {
      checkExpression(node.right)
    } else if (ts.isParenthesizedExpression(node)) checkExpression(node.expression)
  }
  const visit = (node: ts.Node) => {
    if (ts.isJsxText(node)) check(node.text)
    if (ts.isJsxAttribute(node) && visible.has(node.name.getText()) && node.initializer) {
      if (ts.isStringLiteral(node.initializer)) check(node.initializer.text)
      else if (ts.isJsxExpression(node.initializer) && node.initializer.expression) {
        checkExpression(node.initializer.expression)
      }
    }
    if (ts.isJsxExpression(node) && node.expression && !ts.isJsxAttribute(node.parent)) {
      checkExpression(node.expression)
    }
    ts.forEachChild(node, visit)
  }
  visit(file)
  return found
}

describe('hard-coded text', () => {
  test('is recognised', () => {
    const source = `<p title="Hello">Text {ok ? 'Yes' : t('no')} {\`\${n} days\`} × {n}</p>`
    expect(hardCodedText('x', source)).toEqual(['x: Hello', 'x: Text', 'x: Yes', 'x: days'])
  })

  test('is not used in the app', () => {
    const files = readdirSync('src', { recursive: true, encoding: 'utf-8' })
    const components = files.filter((name) => name.endsWith('.tsx'))
    expect(components.length).toBeGreaterThan(3)
    const found = components.flatMap((name) =>
      hardCodedText(name, readFileSync(join('src', name), 'utf-8')),
    )
    expect(found).toEqual([])
  })
})

test('the generated types are up to date', () => {
  const tool = join('node_modules', 'openapi-typescript', 'bin', 'cli.js')
  const types = execFileSync(process.execPath, [tool, 'openapi.json'], { encoding: 'utf-8' })
  expect(readFileSync('src/schema.ts', 'utf-8').trim(), 'run: npm run types').toBe(types.trim())
})
