"""This file defines the format for the scale set files (and related constants)"""

ANCHOR_POS_COL = 'anchor_pos'
ANCHOR_NEG_COL = 'anchor_neg'
SECTION_COL = 'dimension'
TAG_COL = 'tag'
MORPH_COL = 'morph'
# Define tags that should be mapped to 'other'
OTHER_TAGS = {'action', 'example', 'property', 'scripts', 'weaksyn'}
EASY_TAGS = {'core', 'coreM', 'synonym', 'synonymM', 'other', 'otherM', 'poorer', 'poorerM'}
COLUMN_ORDER = ["pair_id", "morph_id", "status", "warn", "dimension", "anchor_pos", "anchor_neg", "orig_pos", "orig_neg", \
                "duplicate_pos", "duplicate_neg", "tag", "morph", "easytag", "source","comment"]
