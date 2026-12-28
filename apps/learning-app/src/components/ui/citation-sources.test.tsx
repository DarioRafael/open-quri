import { afterEach, describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { CitationSources } from '@/components/ui/citation-sources'
import type { CitationSourceItem } from '@/components/ui/citation-sources'
import { useLocaleStore } from '@/stores/localeStore'

const makeSources = (overrides: Partial<CitationSourceItem>[] = []): CitationSourceItem[] =>
  overrides.map((o, i) => ({
    title: `教材${i + 1}`,
    excerpt: `抜粋テキスト ${i + 1}`,
    materialId: `material-${i + 1}`,
    documentType: 'file' as const,
    ...o,
  }))

describe('CitationSources', () => {
  it('sources が空の場合は何も描画しない', () => {
    const { container } = render(<CitationSources sources={[]} />)

    expect(container.firstChild).toBeNull()
  })

  it('3件のsourcesで「3件の引用元」というトリガーボタンを表示する', () => {
    render(<CitationSources sources={makeSources([{}, {}, {}])} />)

    expect(screen.getByText('3件の引用元')).toBeInTheDocument()
  })

  it('1件のsourcesで「1件の引用元」というトリガーボタンを表示する', () => {
    render(<CitationSources sources={makeSources([{}])} />)

    expect(screen.getByText('1件の引用元')).toBeInTheDocument()
  })

  it('トリガーボタンをクリックすると引用元カードが展開される', async () => {
    const user = userEvent.setup()
    const sources = makeSources([
      { title: '機械学習入門', excerpt: 'MLの基礎について説明します' },
      { title: 'ディープラーニング', excerpt: 'ニューラルネットワークの仕組み' },
    ])

    render(<CitationSources sources={sources} />)

    expect(screen.queryByText('機械学習入門')).not.toBeInTheDocument()

    await user.click(screen.getByText('2件の引用元'))

    expect(screen.getByText('機械学習入門')).toBeInTheDocument()
    expect(screen.getByText('ディープラーニング')).toBeInTheDocument()
  })

  it('展開後にソースカードのタイトル・抜粋・ページ番号が表示される', async () => {
    const user = userEvent.setup()
    const sources: CitationSourceItem[] = [
      {
        title: 'Transformer入門',
        excerpt: 'Attention機構の詳細',
        materialId: 'material-42',
        documentType: 'file',
        pageNumber: 15,
      },
    ]

    render(<CitationSources sources={sources} />)
    await user.click(screen.getByText('1件の引用元'))

    expect(screen.getByText('Transformer入門')).toBeVisible()
    expect(screen.getByText('p.15')).toBeVisible()
  })

  it('カードクリックで onSourceClick が呼ばれる (FileDocument)', async () => {
    const user = userEvent.setup()
    const onSourceClick = vi.fn()
    const sources: CitationSourceItem[] = [
      {
        title: '教材A',
        excerpt: '抜粋A',
        materialId: 'mat-1',
        documentType: 'file',
        pageNumber: 3,
      },
    ]

    render(<CitationSources sources={sources} onSourceClick={onSourceClick} />)
    await user.click(screen.getByText('1件の引用元'))
    await user.click(screen.getByText('教材A'))

    expect(onSourceClick).toHaveBeenCalledWith(sources[0])
  })

  it('pageNumber がない場合はページ番号を表示しない', async () => {
    const user = userEvent.setup()
    const sources: CitationSourceItem[] = [
      {
        title: 'ページなし教材',
        excerpt: 'ページ番号なしの抜粋',
        materialId: 'mat-99',
        documentType: 'file',
      },
    ]

    render(<CitationSources sources={sources} />)
    await user.click(screen.getByText('1件の引用元'))

    expect(screen.queryByText(/^p\./)).not.toBeInTheDocument()
  })

  it('複数ソースのうちページ番号を持つものだけページ番号を表示する', async () => {
    const user = userEvent.setup()
    const sources: CitationSourceItem[] = [
      {
        title: '教材1',
        excerpt: '抜粋1',
        materialId: 'mat-1',
        documentType: 'file',
        pageNumber: 5,
      },
      { title: '教材2', excerpt: '抜粋2', materialId: 'mat-2', documentType: 'file' },
    ]

    render(<CitationSources sources={sources} />)
    await user.click(screen.getByText('2件の引用元'))

    expect(screen.getByText('p.5')).toBeVisible()
    expect(screen.queryAllByText(/^p\./)).toHaveLength(1)
  })

  describe('AC2/AC3: LinkDocument の引用元カード', () => {
    it('LinkDocument カードは <a> タグで描画され href が外部 URL に設定される', async () => {
      const user = userEvent.setup()
      const sources: CitationSourceItem[] = [
        {
          title: 'Notion ページ',
          excerpt: '外部リンクの引用',
          materialId: 'mat-link-1',
          documentType: 'link',
          externalUrl: 'https://www.notion.so/some-page',
        },
      ]

      render(<CitationSources sources={sources} />)
      await user.click(screen.getByText('1件の引用元'))

      const link = screen.getByRole('link', { name: /Notion ページ/ })
      expect(link).toHaveAttribute('href', 'https://www.notion.so/some-page')
    })

    it('LinkDocument カードは target="_blank" と rel="noopener noreferrer" を持つ', async () => {
      const user = userEvent.setup()
      const sources: CitationSourceItem[] = [
        {
          title: 'arXiv 論文',
          excerpt: '論文の引用',
          materialId: 'mat-link-2',
          documentType: 'link',
          externalUrl: 'https://arxiv.org/abs/1706.03762',
        },
      ]

      render(<CitationSources sources={sources} />)
      await user.click(screen.getByText('1件の引用元'))

      const link = screen.getByRole('link', { name: /arXiv 論文/ })
      expect(link).toHaveAttribute('target', '_blank')
      expect(link).toHaveAttribute('rel', 'noopener noreferrer')
    })

    it('LinkDocument カードをクリックしても onSourceClick は呼ばれない', async () => {
      const user = userEvent.setup()
      const onSourceClick = vi.fn()
      const sources: CitationSourceItem[] = [
        {
          title: 'Notion ページ',
          excerpt: '外部リンクの引用',
          materialId: 'mat-link-1',
          documentType: 'link',
          externalUrl: 'https://www.notion.so/some-page',
        },
      ]

      render(<CitationSources sources={sources} onSourceClick={onSourceClick} />)
      await user.click(screen.getByText('1件の引用元'))
      await user.click(screen.getByRole('link', { name: /Notion ページ/ }))

      expect(onSourceClick).not.toHaveBeenCalled()
    })
  })

  describe('AC5: FileDocument の引用元カード', () => {
    it('FileDocument カードは <button> タグで描画される（in-app プレビュー導線維持）', async () => {
      const user = userEvent.setup()
      const sources: CitationSourceItem[] = [
        {
          title: 'PDF 教材',
          excerpt: 'ファイル引用',
          materialId: 'mat-file-1',
          documentType: 'file',
        },
      ]

      render(<CitationSources sources={sources} />)
      await user.click(screen.getByText('1件の引用元'))

      expect(screen.getByRole('button', { name: /PDF 教材/ })).toBeInTheDocument()
      // FileDocument は外部リンクではないため <a> としては描画されない
      expect(screen.queryByRole('link', { name: /PDF 教材/ })).not.toBeInTheDocument()
    })

    it('documentType が未指定の場合は FileDocument として扱われ button で描画される', async () => {
      const user = userEvent.setup()
      const sources: CitationSourceItem[] = [
        {
          title: '旧型式の教材',
          excerpt: '抜粋',
          materialId: 'mat-legacy-1',
        },
      ]

      render(<CitationSources sources={sources} />)
      await user.click(screen.getByText('1件の引用元'))

      expect(screen.getByRole('button', { name: /旧型式の教材/ })).toBeInTheDocument()
    })
  })

  describe('引用元の教材の言語', () => {
    afterEach(() => {
      useLocaleStore.setState({ locale: 'ja' })
    })

    it('表示言語と違う言語の教材には言語のラベルを付ける', async () => {
      useLocaleStore.setState({ locale: 'es' })
      const user = userEvent.setup()
      render(<CitationSources sources={makeSources([{ documentLocale: 'ja', pageNumber: 37 }])} />)

      await user.click(screen.getByText('1 fuentes citadas'))

      const badge = screen.getByText('JA')
      expect(badge).toBeVisible()
      expect(badge).toHaveAttribute('title', 'Material en japonés')
    })

    it('表示言語と同じ言語の教材にはラベルを付けない', async () => {
      const user = userEvent.setup()
      render(<CitationSources sources={makeSources([{ documentLocale: 'ja' }])} />)

      await user.click(screen.getByText('1件の引用元'))

      expect(screen.queryByText('JA')).not.toBeInTheDocument()
    })

    it('言語が分からない教材にはラベルを付けない', async () => {
      useLocaleStore.setState({ locale: 'es' })
      const user = userEvent.setup()
      render(<CitationSources sources={makeSources([{}])} />)

      await user.click(screen.getByText('1 fuentes citadas'))

      expect(screen.queryByTitle(/^Material en/)).not.toBeInTheDocument()
    })
  })
})
