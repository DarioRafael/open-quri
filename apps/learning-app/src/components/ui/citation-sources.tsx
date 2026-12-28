import * as React from 'react'
import { FileText, ExternalLink, ChevronDown } from 'lucide-react'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { cn } from '@/lib/utils'
import { useTranslation } from '@/i18n/messages'
import { useLocaleStore, useUiLocale } from '@/stores/localeStore'

/** 引用元1件のデータ */
export interface CitationSourceItem {
  /** 引用元タイトル（教材名など） */
  title: string
  /** 引用テキスト抜粋 */
  excerpt: string
  /** 引用元の教材 ID（プレビュー表示用） */
  materialId: string
  /** `'file'` はアプリ内でプレビューし、`'link'` は externalUrl を別タブで開く。未指定（旧型式）は `'file'` と同じ */
  documentType?: 'file' | 'link'
  /** `documentType === 'link'` のときは必ず HTTP(S) URL が入り、それ以外は null */
  externalUrl?: string | null
  /** ページ番号（任意）。引用元のドキュメント内の位置で、別のドキュメントの同じ番号へは対応づけない */
  pageNumber?: number
  /** 回答が参照した版の ID で、表示言語では選び直さない。版を特定できない旧引用は null、旧サーバーでは undefined */
  documentId?: string | null
  /** 引用元のドキュメントの言語コード。documentId が null / 未指定のときは null / 未指定。 */
  documentLocale?: string | null
}

/** アシスタント回答の引用元を、件数を出す折りたたみリストで表示する */
function CitationSources({
  sources,
  onSourceClick,
  className,
  ...props
}: React.ComponentProps<'div'> & {
  /** 引用元リスト */
  sources: CitationSourceItem[]
  /** FileDocument 引用元カードクリック時のコールバック */
  onSourceClick?: (source: CitationSourceItem) => void
}) {
  if (sources.length === 0) return null

  return (
    <Collapsible>
      <div data-slot="citation-sources" className={cn('mt-3', className)} {...props}>
        <CitationSourcesTrigger count={sources.length} />
        <CollapsibleContent>
          <div className="mt-2 flex flex-wrap gap-1.5">
            {sources.map((source, i) => (
              <CitationSourceCard key={i} {...source} onFileClick={() => onSourceClick?.(source)} />
            ))}
          </div>
        </CollapsibleContent>
      </div>
    </Collapsible>
  )
}

function CitationSourcesTrigger({ count }: { count: number }) {
  const t = useTranslation()
  return (
    <CollapsibleTrigger className="group inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-1 py-1 text-xs text-foreground/70">
      <span>{t('citation_sources_count', { count })}</span>
      <ChevronDown className="size-3 transition-transform group-data-[state=open]:rotate-180" />
    </CollapsibleTrigger>
  )
}

/** 言語コードを表示言語での言語名にする (例: ja → japonés)。名前を出せない環境ではコードを返す */
function languageName(code: string, uiLocale: string): string {
  try {
    return new Intl.DisplayNames([uiLocale], { type: 'language' }).of(code) ?? code
  } catch {
    return code
  }
}

/** 教材の言語が学習者の表示言語と違うときだけ、言語コードのラベル (JA など) を出す */
function CitationSourceLanguage({ documentLocale }: { documentLocale?: string | null }) {
  const t = useTranslation()
  const locale = useLocaleStore((s) => s.locale)
  const uiLocale = useUiLocale()
  if (!documentLocale || documentLocale === locale) return null
  const label = t('citation_source_language', { language: languageName(documentLocale, uiLocale) })
  return (
    <span
      title={label}
      aria-label={label}
      className="shrink-0 rounded-sm border border-border px-1 text-[10px] font-medium leading-4 text-foreground/60"
    >
      {documentLocale.toUpperCase()}
    </span>
  )
}

function CitationSourceCard({
  title,
  pageNumber,
  documentType,
  externalUrl,
  documentLocale,
  onFileClick,
}: Omit<CitationSourceItem, 'materialId' | 'excerpt'> & { onFileClick?: () => void }) {
  const isLink = documentType === 'link'

  const cardClassName =
    'inline-flex cursor-pointer items-center gap-1.5 rounded-full border border-border px-3 py-1.5 text-sm text-foreground transition-colors hover:bg-secondary/80'

  const content = (
    <>
      {isLink ? (
        <ExternalLink className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
      ) : (
        <FileText className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
      )}
      <span className="truncate" lang={documentLocale ?? undefined}>
        {title}
      </span>
      <CitationSourceLanguage documentLocale={documentLocale} />
      {pageNumber != null && (
        <span className="shrink-0 text-xs text-foreground/60">p.{pageNumber}</span>
      )}
    </>
  )

  if (isLink && externalUrl != null) {
    return (
      <a
        href={externalUrl}
        target="_blank"
        rel="noopener noreferrer"
        data-slot="citation-source-card"
        className={cardClassName}
      >
        {content}
      </a>
    )
  }

  return (
    <button
      type="button"
      onClick={onFileClick}
      data-slot="citation-source-card"
      className={cardClassName}
    >
      {content}
    </button>
  )
}

export { CitationSources, CitationSourcesTrigger, CitationSourceCard }
